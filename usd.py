"""USDZ export for iOS AR Quick Look (the only no-app AR path on iPhone).

* Same flip-book approach as the glTF: one Mesh prim per frame, shown via
  near-step scale keyframes (Quick Look plays transform animation; it does
  not animate visibility).
* Quick Look ignores vertex colours, so colour-by-field surfaces get a
  texture coordinate u = normalised scalar and a 256x1 colormap texture.
"""
from __future__ import annotations

import os
import shutil
import struct
import tempfile
import zlib

import numpy as np

from .colormaps import apply_cmap

EPS = 0.01  # time codes; makes linear interpolation behave like a step


def _png(path, rgba):
    h, w = rgba.shape[:2]
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def write_usdz(scene, path):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt

    tmp = tempfile.mkdtemp(prefix="mat2ar_usd_")
    usdc = os.path.join(tmp, "scene.usdc")
    stage = Usd.Stage.CreateNew(usdc)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    nF = len(scene["frames"])
    stage.SetTimeCodesPerSecond(scene["fps"] or 10)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(max(nF - EPS, 0))
    # shared key times: each frame boundary k gets keys at k - EPS and k
    key_times = sorted({0.0, max(nF - EPS, 0)} | {float(k) for k in range(1, nF)}
                       | {k - EPS for k in range(1, nF)})
    root = UsdGeom.Xform.Define(stage, "/Root")
    stage.SetDefaultPrim(root.GetPrim())

    for li, L in enumerate(scene["layers"]):
        spec = L["spec"]
        lname = f"L{li}_" + "".join(c if c.isalnum() else "_" for c in spec.get("name", "layer"))
        lpath = f"/Root/{lname}"
        UsdGeom.Xform.Define(stage, lpath)

        # material
        mpath = f"{lpath}/Mat"
        mat = UsdShade.Material.Define(stage, mpath)
        sh = UsdShade.Shader.Define(stage, f"{mpath}/PBR")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(spec.get("opacity", 1.0)))
        textured = any(isinstance(m, dict) and "cnorm" in m for m in L["frames"])
        if textured:
            tex = f"cmap_{li}.png"
            strip = apply_cmap(np.linspace(0, 1, 256), spec.get("cmap", "coolwarm"), (0, 1))
            _png(os.path.join(tmp, tex), np.repeat(strip[None], 4, 0))
            rd = UsdShade.Shader.Define(stage, f"{mpath}/st")
            rd.CreateIdAttr("UsdPrimvarReader_float2")
            rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tx = UsdShade.Shader.Define(stage, f"{mpath}/Tex")
            tx.CreateIdAttr("UsdUVTexture")
            tx.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(tex)
            tx.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
            tx.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
            tx.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rd.ConnectableAPI(), "result")
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tx.ConnectableAPI(), "rgb")
        else:
            sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*_hex_rgb(spec.get("color", "#cccccc"))))
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")

        for fi, m in enumerate(L["frames"]):
            fpath = f"{lpath}/F{fi:04d}"
            xf = UsdGeom.Xform.Define(stage, fpath)
            if isinstance(m, dict) and len(m["indices"]):
                mesh = UsdGeom.Mesh.Define(stage, f"{fpath}/Geo")
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(m["positions"], np.float32)))
                idx = np.ascontiguousarray(m["indices"], np.int32)
                mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(idx), 3, np.int32)))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(idx.ravel()))
                mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(m["normals"], np.float32)))
                mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                mesh.CreateDoubleSidedAttr(True)
                lo, hi = m["positions"].min(0), m["positions"].max(0)
                mesh.CreateExtentAttr([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))])
                if textured and "cnorm" in m:
                    st = np.stack([m["cnorm"], np.full_like(m["cnorm"], 0.5)], 1).astype(np.float32)
                    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
                    pv.Set(Vt.Vec2fArray.FromNumpy(st))
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
            if not L["static"] and nF > 1:
                op = xf.AddScaleOp()
                # Every frame prim gets keys at the SAME times spanning the whole
                # timeline. Quick Look/RealityKit loops each prim's animation over
                # that prim's own key range, so per-frame key ranges desync.
                for t in key_times:
                    s = 1.0 if fi <= t < fi + 1 - EPS / 2 else 0.0
                    op.Set(Gf.Vec3f(s, s, s), Usd.TimeCode(t))

    stage.GetRootLayer().Save()
    out_tmp = os.path.join(tmp, "out.usdz")
    cwd = os.getcwd()
    try:
        os.chdir(tmp)  # packager resolves the texture paths relative to cwd/layer
        ok = UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath("scene.usdc"), "out.usdz")
    finally:
        os.chdir(cwd)
    if not ok:
        raise RuntimeError("USDZ packaging failed")
    shutil.move(out_tmp, path)
    shutil.rmtree(tmp, ignore_errors=True)
    return os.path.getsize(path)
