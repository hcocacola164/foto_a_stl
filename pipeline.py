from __future__ import annotations

import io
import os
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

import trimesh
from gradio_client import Client, handle_file
from PIL import Image


def remove_background_if_requested(image_bytes: bytes, enabled: bool) -> bytes:
    if not enabled:
        return image_bytes
    try:
        from rembg import remove  # type: ignore

        return remove(image_bytes)
    except Exception:
        return image_bytes


def find_first_mesh_file(root: Path) -> Optional[Path]:
    exts = (".glb", ".gltf", ".obj", ".ply", ".stl")
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in exts:
            return path
    return None


def generate_stl_from_image(
    image_bytes: bytes,
    space_id: str,
    hf_token: str = "",
    api_name: str = "/shape_generation",
    remove_bg: bool = True,
    steps: int = 30,
    guidance_scale: float = 5.0,
    octree_resolution: int = 256,
    target_height_mm: float = 120.0,
    log: Optional[Callable[[str], None]] = None,
) -> Path:
    def emit(msg: str) -> None:
        if log:
            log(msg)

    clean_bytes = remove_background_if_requested(image_bytes, remove_bg)

    with tempfile.TemporaryDirectory(prefix="img2stl_") as tmp:
        tmp_dir = Path(tmp)
        input_path = tmp_dir / "input.png"
        Image.open(io.BytesIO(clean_bytes)).convert("RGBA").save(input_path)

        emit(f"Conectando con el Space: {space_id}")
        client = Client(space_id, token=hf_token.strip() or None)

        endpoint = (api_name or "/shape_generation").strip()
        emit(f"Enviando imagen a {endpoint} (puede tardar por cola o GPU)...")

        img_file = handle_file(str(input_path))
        result = client.predict(
            None,                     # caption
            img_file,                 # image
            None,                     # mv_image_front
            None,                     # mv_image_back
            None,                     # mv_image_left
            None,                     # mv_image_right
            int(steps),               # steps
            float(guidance_scale),    # guidance_scale
            1234,                     # seed
            int(octree_resolution),   # octree_resolution
            bool(remove_bg),          # check_box_rembg
            8000,                     # num_chunks
            True,                     # randomize_seed
            api_name=endpoint,
        )

        mesh_candidate: Optional[Path] = None

        def scan(obj) -> None:
            nonlocal mesh_candidate
            if mesh_candidate is not None:
                return
            if isinstance(obj, str):
                p = Path(obj)
                if p.exists() and p.suffix.lower() in (".glb", ".gltf", ".obj", ".ply", ".stl"):
                    mesh_candidate = p
            elif isinstance(obj, dict):
                for v in obj.values():
                    scan(v)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    scan(item)

        scan(result)
        if mesh_candidate is None:
            mesh_candidate = find_first_mesh_file(tmp_dir)

        if mesh_candidate is None or not mesh_candidate.exists():
            raise RuntimeError(
                "El Space no devolvio un archivo de malla reconocible (.glb/.obj/.stl). "
                "Revisa si hubo limite de cuota ZeroGPU o si cambio la firma."
            )

        emit(f"Malla recibida: {mesh_candidate.name}. Convirtiendo y escalando a STL...")
        loaded = trimesh.load(mesh_candidate, force="mesh")

        if isinstance(loaded, trimesh.Scene):
            meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not meshes:
                raise RuntimeError("La escena 3D no contiene geometria imprimible.")
            mesh = trimesh.util.concatenate(meshes)
        elif isinstance(loaded, trimesh.Trimesh):
            mesh = loaded
        else:
            raise RuntimeError("Formato de geometria no soportado por trimesh.")

        mesh.process(validate=True)
        non_deg = mesh.nondegenerate_faces()
        if non_deg is not None and len(non_deg) > 0:
            mesh.update_faces(non_deg)
        mesh.remove_unreferenced_vertices()
        bounds = mesh.bounds
        current_height = float(bounds[1][2] - bounds[0][2])
        if current_height > 1e-6:
            scale = target_height_mm / current_height
            mesh.apply_scale(scale)

        bounds = mesh.bounds
        mesh.apply_translation([
            -((bounds[0][0] + bounds[1][0]) / 2.0),
            -((bounds[0][1] + bounds[1][1]) / 2.0),
            -bounds[0][2],
        ])

        out_dir = Path(os.environ.get("STL_OUT_DIR", Path.cwd() / "output"))
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "figura_3d.stl"
        mesh.export(out_path, file_type="stl")

        shutil.copy2(out_path, tmp_dir / "backup.stl")
        emit(f"Listo: {out_path}")
        return out_path