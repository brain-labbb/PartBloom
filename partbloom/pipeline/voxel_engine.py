"""Agent-editable, part-aware 64^3 voxel canvas.

Internal coordinate convention: (x, y, z) with x right, y depth, z up.
Export keeps each part's solid material as drawn (dense_parts.npz); the
refinement stage sends their union to TRELLIS without shell extraction.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


from connectivity import pieces, owner_grid, detail_order

TARGET_OPS = ("target_trim", "target_fill", "target_shell")


class VoxelCanvas:
    def __init__(self, resolution: int = 64):
        if resolution != 64:
            raise ValueError("This MVP is intentionally locked to resolution=64")
        self.n = resolution
        self.parts: dict[str, np.ndarray] = {}
        self.action_log: list[dict[str, Any]] = []
        # Optional voxel target (target_guidance.load_saved); enables target_fit and the target ops.
        self.target: dict | None = None
        # Detail ownership: with the plan's parts set,
        # every voxel several parts share goes to the more detailed part after every edit (resolve).
        self.plan_parts: list | None = None
        self.ceded: dict[str, dict[str, int]] = {}  # part -> {detail part: voxels it gave up}, whole run

    def _part(self, name: str) -> np.ndarray:
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][\w-]{0,39}", name):
            raise ValueError("part must be a short name, like 'seat' or 'back_left_leg'")
        if name not in self.parts:
            self.parts[name] = np.zeros((self.n, self.n, self.n), dtype=bool)
        return self.parts[name]

    @staticmethod
    def _integer(value: Any, label: str, low: int, high: int) -> int:
        if isinstance(value, bool) or int(value) != value:
            raise ValueError(f"{label} must be an integer")
        i = int(value)
        if i < low or i > high:
            raise ValueError(f"{label} must be between {low} and {high}")
        return i

    def paint_polygon(self, part: str, plane: str, start: int, end: int,
                      vertices: list[list[int]], mode: str = "add") -> dict:
        """Paint an arbitrary polygon on a 2D voxel slice range, inclusive.

        xy extrudes along z; xz along y; yz along x.
        This is editing the grid itself, not creating a persistent primitive.
        """
        if plane not in {"xy", "xz", "yz"}:
            raise ValueError("plane must be xy, xz or yz")
        if mode not in {"add", "erase"}:
            raise ValueError("mode must be add or erase")
        start = self._integer(start, "start", 0, self.n - 1)
        end = self._integer(end, "end", start, self.n - 1)
        if not 3 <= len(vertices) <= 24:
            raise ValueError("polygon needs 3..24 vertices")
        clean = []
        for v in vertices:
            if not isinstance(v, (tuple, list)) or len(v) != 2:
                raise ValueError("each vertex must be [u,v]")
            clean.append(tuple(self._integer(c, "vertex coordinate", 0, self.n - 1) for c in v))
        im = Image.new("1", (self.n, self.n), color=0)
        ImageDraw.Draw(im).polygon(clean, fill=1)
        mask_uv = np.asarray(im, dtype=bool).T  # PIL is [v,u], grid is [u,v]
        if not mask_uv.any():
            raise ValueError("polygon has zero area")
        arr = self._part(part)
        change = arr if mode == "add" else ~arr
        before = int(arr.sum())
        for k in range(start, end + 1):
            if plane == "xy":
                plane_data = arr[:, :, k]
            elif plane == "xz":
                plane_data = arr[:, k, :]
            else:
                plane_data = arr[k, :, :]
            if mode == "add":
                plane_data |= mask_uv
            else:
                plane_data &= ~mask_uv
        return {"part": part, "operation": "polygon", "voxel_count": int(arr.sum()),
                "delta": int(arr.sum()) - before}

    def paint_brush(self, part: str, points: list[list[int]], radius: int = 2,
                    mode: str = "add") -> dict:
        """Paint a 3D polyline with a spherical voxel brush."""
        radius = self._integer(radius, "radius", 1, 8)
        if mode not in {"add", "erase"}:
            raise ValueError("mode must be add or erase")
        if not isinstance(points, list) or not 1 <= len(points) <= 32:
            raise ValueError("points must contain 1..32 [x,y,z] locations")
        points_arr = []
        for p in points:
            if not isinstance(p, (tuple, list)) or len(p) != 3:
                raise ValueError("each point must be [x,y,z]")
            points_arr.append(np.array([self._integer(v, "brush coordinate", 0, self.n-1) for v in p]))
        arr = self._part(part)
        before = int(arr.sum())
        centers = []
        for a, b in zip(points_arr, points_arr[1:]):
            steps = int(np.max(np.abs(b - a))) + 1
            centers.extend(np.rint(np.linspace(a, b, steps)).astype(int))
        if len(points_arr) == 1:
            centers = [points_arr[0]]
        for p in centers:
            x0, y0, z0 = np.maximum(p - radius, 0)
            x1, y1, z1 = np.minimum(p + radius + 1, self.n)
            x, y, z = np.ogrid[x0:x1, y0:y1, z0:z1]
            brush = (x-p[0])**2 + (y-p[1])**2 + (z-p[2])**2 <= radius**2
            region = arr[x0:x1, y0:y1, z0:z1]
            if mode == "add":
                region |= brush
            else:
                region &= ~brush
        return {"part": part, "operation": "brush", "voxel_count": int(arr.sum()),
                "delta": int(arr.sum()) - before}

    def translate(self, part: str, delta: list[int]) -> dict:
        if part not in self.parts:
            raise ValueError(f"unknown part: {part}")
        if not isinstance(delta, (tuple, list)) or len(delta) != 3:
            raise ValueError("delta must be [dx,dy,dz]")
        delta = np.array([self._integer(v, "delta", -63, 63) for v in delta])
        src = np.argwhere(self.parts[part])
        shifted = src + delta
        dst = np.zeros_like(self.parts[part])
        mask = np.all((shifted >= 0) & (shifted < self.n), axis=1)
        valid = shifted[mask]
        if len(valid):
            dst[tuple(valid.T)] = True
        self.parts[part] = dst
        return {"part": part, "operation": "translate", "kept": int(mask.sum()),
                "clipped": int((~mask).sum())}

    def clear(self, part: str) -> dict:
        if part not in self.parts:
            raise ValueError(f"unknown part: {part}")
        count = int(self.parts.pop(part).sum())
        return {"part": part, "operation": "clear", "removed": count}

    def _box(self, edit: dict, required: bool):
        """Inclusive box lo=[x0,y0,z0]..hi=[x1,y1,z1] as slices; the whole grid when optional and absent."""
        if "lo" not in edit and "hi" not in edit and not required:
            return (slice(None),) * 3
        lo, hi = edit.get("lo"), edit.get("hi")
        if not isinstance(lo, (list, tuple)) or not isinstance(hi, (list, tuple)) or len(lo) != 3 or len(hi) != 3:
            raise ValueError("lo and hi must both be [x,y,z]")
        lo = [self._integer(v, "lo", 0, self.n - 1) for v in lo]
        hi = [self._integer(v, "hi", a, self.n - 1) for v, a in zip(hi, lo)]
        return tuple(slice(a, b + 1) for a, b in zip(lo, hi))

    def shape_op(self, edit: dict) -> dict:
        """ellipsoid (add / erase / intersect), and with a voxel target: target_trim, target_fill, target_shell.
        target_fill / target_trim copy from the target; target_shell and fill by priority:
        target_fill / target_shell also take the cells other parts hold, and resolve() then gives every shared
        cell to the more detailed part whatever the order ('overlap' is accepted but no longer matters);
        target_shell adds only the target's outer layer (depth 1..8 cells) so the Agent builds the interior
        (drawer boxes, cavities behind doors) itself."""
        from scipy import ndimage as ndi
        op, part = edit["op"], edit["part"]
        if op in TARGET_OPS and self.target is None:
            raise ValueError(f"{op} needs a voxel target, and this run has none")
        arr = self._part(part)
        before, old = int(arr.sum()), arr.copy()
        box = np.zeros(arr.shape, bool)
        if op == "ellipsoid":
            mode = edit.get("mode", "add")
            if mode not in ("add", "erase", "intersect"):
                raise ValueError("ellipsoid mode must be add, erase or intersect")
            center, radii = edit.get("center"), edit.get("radii")
            if not isinstance(center, (list, tuple)) or not isinstance(radii, (list, tuple)) \
                    or len(center) != 3 or len(radii) != 3:
                raise ValueError("ellipsoid needs center [x,y,z] and radii [rx,ry,rz]")
            c = np.array([self._integer(v, "center", 0, self.n - 1) for v in center], float)
            r = np.array([self._integer(v, "radii", 1, 64) for v in radii], float)
            x, y, z = np.ogrid[:self.n, :self.n, :self.n]
            inside = ((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2 <= 1.
            if mode == "add":
                arr |= inside
            elif mode == "erase":
                arr &= ~inside
            else:
                box[self._box(edit, False)] = True
                arr &= inside | ~box
        elif op == "target_trim":
            margin = self._integer(edit.get("margin", 1), "margin", 0, 3)
            near = self.target["solid"]
            if margin:
                near = ndi.binary_dilation(near, ndi.generate_binary_structure(3, 1), iterations=margin)
            box[self._box(edit, False)] = True
            arr &= near | ~box
        else:
            box[self._box(edit, True)] = True
            source = self.target["solid"]
            if op == "target_shell":
                depth = self._integer(edit.get("depth", 2), "depth", 1, 8)
                source = source & ~ndi.binary_erosion(source, ndi.generate_binary_structure(3, 1),
                                                       iterations=depth, border_value=0)
            if not isinstance(edit.get("overlap", False), bool):
                raise ValueError("overlap must be true or false")
            arr |= source & box   # shared cells are settled by detail priority in resolve()
        if not arr.any() and before:
            arr[...] = old
            raise ValueError(f"{op} would leave part {part} empty; use a different box or op")
        return {"part": part, "operation": op, "voxel_count": int(arr.sum()), "delta": int(arr.sum()) - before}

    def priority(self, names):
        return detail_order(self.plan_parts, names)

    def resolve(self) -> dict:
        """A voxel several parts share goes to the more detailed part (a child over its parent, otherwise the
        smaller planned bbox); the others lose it. A part is never emptied: one whose voxels all lie in
        higher-priority parts keeps them. Returns {(loser, winner): voxels moved}."""
        names = [n for n in self.parts if self.parts[n].any()]
        if self.plan_parts is None or len(names) < 2:
            return {}
        volumes = [self.parts[n] for n in names]
        if not (np.sum(volumes, 0) > 1).any():
            return {}
        owner = owner_grid(volumes, self.priority(names))
        for i, volume in enumerate(volumes):
            if not (owner == i).any():
                owner[volume] = i
        moved = {}
        for i, (name, volume) in enumerate(zip(names, volumes)):
            lost = volume & (owner != i)
            for j in np.unique(owner[lost]):
                moved[(name, names[j])] = int((lost & (owner == j)).sum())
            volume &= owner == i  # in place: the canvas keeps its arrays
        return moved

    def apply(self, edit: dict) -> dict:
        """Validated executor for LLM-suggested edit operations; never eval code."""
        op = edit.get("op")
        if op == "ellipsoid" or op in TARGET_OPS:
            result = self.shape_op(edit)
        elif op == "polygon":
            result = self.paint_polygon(edit["part"], edit["plane"], edit["start"],
                                        edit["end"], edit["vertices"], edit.get("mode", "add"))
        elif op == "brush":
            result = self.paint_brush(edit["part"], edit["points"],
                                      edit.get("radius", 2), edit.get("mode", "add"))
        elif op == "move":
            result = self.translate(edit["part"], edit["delta"])
        elif op == "clear":
            result = self.clear(edit["part"])
        else:
            raise ValueError(f"unknown edit op: {op}")
        moved = self.resolve()
        if moved:
            part = edit.get("part")
            for (loser, winner), count in moved.items():
                self.ceded.setdefault(loser, {})
                self.ceded[loser][winner] = self.ceded[loser].get(winner, 0) + count
            took = {loser: n for (loser, winner), n in moved.items() if winner == part}
            gave = {winner: n for (loser, winner), n in moved.items() if loser == part}
            if took:
                result["voxels_carved_from"] = took
            if gave:
                result["voxels_kept_by_detail_parts"] = gave
                result["delta"] = result.get("delta", 0) - sum(gave.values())
            if part in self.parts:
                result["voxel_count"] = int(self.parts[part].sum())
        self.action_log.append({"edit": edit, "result": result})
        return result

    def summary(self) -> dict:
        parts = {}
        union = np.zeros((self.n,)*3, dtype=bool)
        for name, vol in self.parts.items():
            coords = np.argwhere(vol)
            overlap = int((union & vol).sum())
            union |= vol
            parts[name] = {
                "occupied": int(len(coords)),
                "bbox_min": coords.min(axis=0).tolist() if len(coords) else None,
                "bbox_max": coords.max(axis=0).tolist() if len(coords) else None,
                "overlap_with_earlier_parts": overlap,
            }
            count, report = pieces(vol)   # one face-connected piece per part (connectivity.py)
            parts[name]["connected_pieces"] = count
            if count > 1:
                parts[name]["pieces"] = report
        summary = {"resolution": self.n, "coordinate_order": "xyz", "parts": parts,
                   "total_unique_solid_voxels": int(union.sum()),
                   "edit_count": len(self.action_log)}
        if self.plan_parts is not None and self.parts:
            order = list(self.parts)
            summary["ownership_priority"] = [order[i] for i in self.priority(order)]
            for name, ceded in self.ceded.items():
                if name in parts and ceded:
                    parts[name]["ceded_to_detail_parts"] = ceded
        names = [n for n in self.parts if self.parts[n].any()]
        if self.target is not None and names:
            from target_guidance import fit
            report = fit([self.parts[n] for n in names], names, self.target)
            for name in names:
                parts[name]["outside_target_voxels"] = report["outside_target_voxels"][name]
            summary["target_fit"] = {key: report[key] for key in ("views", "shell_coverage", "precision", "envelope", "iou_3d", "fit", "regions")}
        return summary

    def export(self, output_dir: str | Path, reference_image: str | Path | None = None) -> dict:
        """Save each nonempty part's dense material, in canvas order, plus its index."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if reference_image is not None:
            Image.open(reference_image).convert("RGB").save(out / "cond_img.png")
        names = list(self.parts)
        volumes = np.stack([self.parts[name] for name in names], axis=0) if names else np.zeros((0,64,64,64), bool)
        np.savez_compressed(out / "dense_parts.npz", names=np.array(names), volumes=volumes)
        used = np.zeros((self.n,)*3, bool)
        index = []
        for name, vol in self.parts.items():
            if not vol.any():
                continue
            index.append({"index": len(index), "part": name, "voxels": int(vol.sum()),
                          "overlap_with_earlier_parts": int((vol & used).sum())})
            used |= vol
        if not index:
            raise ValueError("Cannot export an empty voxel canvas")
        (out / "part_index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf8")
        (out / "summary.json").write_text(json.dumps(self.summary(), ensure_ascii=False, indent=2), encoding="utf8")
        (out / "edits.json").write_text(json.dumps(self.action_log, ensure_ascii=False, indent=2), encoding="utf8")
        return {"parts": len(index), "material_voxels": int(used.sum()), "output_dir": str(out)}

    @classmethod
    def from_npz(cls, path: str | Path) -> "VoxelCanvas":
        with np.load(path) as data:
            names = [str(n) for n in data["names"]]
            volumes = data["volumes"]
        canvas = cls(64)
        for name, volume in zip(names, volumes):
            if volume.shape != (64,64,64):
                raise ValueError("Bad volume shape")
            canvas.parts[name] = volume.astype(bool)
        return canvas
