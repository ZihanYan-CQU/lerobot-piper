"""Render a measured Isaac Sim link trajectory with the pinned Dobot USD meshes and encode an MP4."""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, Usd, UsdGeom
from vtkmodules import vtkRenderingOpenGL2  # noqa: F401 (register the EGL backend)
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkRenderingCore import (
    vtkActor,
    vtkLight,
    vtkPolyDataMapper,
    vtkRenderer,
    vtkRenderWindow,
    vtkWindowToImageFilter,
)

WIDTH, HEIGHT = 1280, 720
SCENE_SIZE = (882, 536)
BLUE, AMBER = "#68c1ee", "#ffb85c"
WHITE, MUTED, BG = "#f2f6fa", "#a5b6c4", "#101b25"
STAGES = {
    "autonomous": ("自主推理", "主手跟随同侧从臂的实测位置。"),
    "paused": ("暂停", "从臂保持，主手可独立移动。"),
    "rejected": ("接管被拒", "主从超出容差，从臂继续保持。"),
    "aligning": ("手动对齐", "操作者将主手移回从臂位置。"),
    "expert": ("人工接管", "主手给出专家动作，从臂执行。"),
    "reset": ("结束接管", "保存本轮数据，从臂复位。"),
    "preparing": ("准备恢复自主", "主手平滑移向从臂的复位位置。"),
    "resumed": ("恢复自主", "策略重新驱动从臂，主手跟随。"),
}


def make_actor(mesh, link, cache):
    # The pinned CAD export uses triangulated face-varying normals. Keep the visual geometry only.
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    if not np.all(counts == 3):
        raise ValueError(f"Expected triangles at {mesh.GetPath()}")
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    points = np.asarray(mesh.GetPointsAttr().Get())[indices]
    normals = np.asarray(mesh.GetNormalsAttr().Get())
    if mesh.GetNormalsInterpolation() != "faceVarying" or normals.shape != points.shape:
        raise ValueError(f"Expected a CAD normal per triangle vertex at {mesh.GetPath()}")
    relative, _ = cache.ComputeRelativeTransform(mesh.GetPrim(), link)
    matrix = np.asarray(relative)
    vertices = vtkPoints()
    vertices.SetData(numpy_to_vtk((points @ matrix[:3, :3] + matrix[3, :3]).astype("f4"), deep=True))
    cells = vtkCellArray()
    cells.SetData(3, numpy_to_vtkIdTypeArray(np.arange(len(indices), dtype=np.int64), deep=True))
    data = vtkPolyData()
    data.SetPoints(vertices)
    data.SetPolys(cells)
    data.GetPointData().SetNormals(
        numpy_to_vtk((normals @ np.linalg.inv(matrix[:3, :3]).T).astype("f4"), deep=True)
    )
    mapper = vtkPolyDataMapper()
    mapper.SetInputData(data)
    mapper.ScalarVisibilityOff()
    actor = vtkActor()
    actor.SetMapper(mapper)
    name = link.GetName()
    color = (0.38, 0.72, 0.90) if name.startswith(("J1_", "J2_")) else (0.94, 0.64, 0.30)
    if name == "base_link":
        color = (0.51, 0.57, 0.61)
    actor.GetProperty().SetColor(color)
    actor.GetProperty().SetAmbient(0.26)
    actor.GetProperty().SetDiffuse(0.73)
    actor.GetProperty().SetSpecular(0.20)
    actor.GetProperty().SetSpecularPower(26)
    return actor


class ModelView:
    def __init__(self, asset, link_names, *, size=SCENE_SIZE):
        stage = Usd.Stage.Open(str(asset.resolve()))
        cache = UsdGeom.XformCache()
        renderer = vtkRenderer()
        renderer.SetBackground(0.085, 0.135, 0.175)
        renderer.SetBackground2(0.14, 0.21, 0.26)
        renderer.GradientBackgroundOn()
        transforms = {}
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and "/visuals/" in str(prim.GetPath()):
                link_path = str(prim.GetPath()).split("/visuals/", 1)[0]
                link = stage.GetPrimAtPath(link_path)
                actor = make_actor(UsdGeom.Mesh(prim), link, cache)
                transform = transforms.setdefault(link.GetName(), vtkMatrix4x4())
                actor.SetUserMatrix(transform)
                renderer.AddActor(actor)
        if set(link_names) != transforms.keys():
            raise ValueError("The recorded rigid bodies do not match the supplied USD visuals")
        self.transforms = [transforms[name] for name in link_names]
        for position, intensity in [((-1, -2, 3), 0.9), ((2, -0.5, 1.8), 0.55), ((0.6, 1.3, 2), 0.42)]:
            light = vtkLight()
            light.SetPosition(*position)
            light.SetFocalPoint(0.53, -0.25, 0.25)
            light.SetIntensity(intensity)
            renderer.AddLight(light)
        camera = renderer.GetActiveCamera()
        camera.SetPosition(0.68, -2.30, 1.73)
        camera.SetFocalPoint(0.53, -0.21, 0.23)
        camera.SetViewUp(0, 0, 1)
        camera.ParallelProjectionOn()
        camera.SetParallelScale(0.52)
        camera.SetClippingRange(0.05, 8)
        self.window = vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetMultiSamples(4)
        self.window.SetSize(*size)
        self.window.AddRenderer(renderer)
        self.pixels = vtkWindowToImageFilter()
        self.pixels.SetInput(self.window)
        self.pixels.SetInputBufferTypeToRGB()
        self.pixels.ReadFrontBufferOff()
        self.pixels.ShouldRerenderOff()

    def draw(self, poses):
        for transform, (x, y, z, qx, qy, qz, qw) in zip(self.transforms, poses, strict=True):
            matrix = Gf.Matrix4d(1)
            matrix.SetRotate(Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)))
            matrix.SetTranslateOnly(Gf.Vec3d(x, y, z))
            transform.DeepCopy(np.asarray(matrix).T.ravel())
        self.window.Render()
        self.pixels.Modified()
        self.pixels.Update()
        rgb = vtk_to_numpy(self.pixels.GetOutput().GetPointData().GetScalars())
        width, height = self.window.GetSize()
        return Image.fromarray(np.flipud(rgb.reshape(height, width, 3)))


def base_yaws(links, names):
    """Measure the four base turns about the same world Z axis, relative to frame zero."""
    result = []
    for arm in (1, 2, 3, 4):
        quats = links[:, list(names).index(f"J{arm}_1"), 3:]
        rotations = [Gf.Quatd(w, Gf.Vec3d(x, y, z)).GetNormalized() for x, y, z, w in quats]
        inverse_start = rotations[0].GetInverse()
        directions = np.asarray([(q * inverse_start).Transform(Gf.Vec3d.XAxis()) for q in rotations])
        result.append(np.degrees(np.arctan2(directions[:, 1], directions[:, 0])))
    return np.column_stack(result)


def compose(scene, hands, follower, yaw, label, following, elapsed, duration, fonts):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    canvas.paste(scene, (24, 92))
    draw = ImageDraw.Draw(canvas)

    def write(xy, value, size=22, fill=WHITE):
        draw.text(xy, value, font=fonts[size], fill=fill, anchor="lt")

    write((28, 31), "Dobot X-Trainer   双臂与双主手", 34)
    write((962, 42), f"Isaac Sim  ·  {elapsed:04.1f} / {duration:.1f} s", 20, MUTED)
    draw.line((932, 100, 932, 622), fill="#374855", width=1)
    stage, detail = STAGES.get(
        label,
        ("主手跟随", "跟随同侧从臂的实测位置。") if following else ("主手独立", "操作者可独立移动两只主手。"),
    )
    write((960, 119), stage, 34, AMBER if label in ("rejected", "expert", "aligning") else BLUE)
    write((960, 173), detail, 18)
    write((960, 236), "底座转角", 20)
    write((1067, 236), "从臂", 18, BLUE)
    write((1172, 236), "主手", 18, AMBER)
    for k, side in enumerate(("左", "右")):
        y = 277 + k * 36
        write((960, y), side, 20, MUTED)
        write((1051, y), f"{yaw[k]:+.1f}°", 22)
        write((1157, y), f"{yaw[k + 2]:+.1f}°", 22)
    write((960, 368), "夹爪开度", 20)
    for side, index, y in [("左", 6, 405), ("右", 13, 441)]:
        write((960, y), side, 20, MUTED)
        write((1065, y), f"{follower[index]:.2f}", 22)
        write((1171, y), f"{hands[index]:.2f}", 22)
    write((960, 503), "各侧最大关节差", 20)
    for side, offset, y in [("左", 0, 543), ("右", 7, 579)]:
        delta = np.max(np.abs(hands[offset : offset + 6] - follower[offset : offset + 6]))
        write((960, y), side, 20, MUTED)
        write((1049, y), f"{np.degrees(delta):.1f}°", 22)
    for x, c, caption in [(30, BLUE, "从臂 J1 / J2"), (236, AMBER, "主手 J3 / J4")]:
        draw.ellipse((x, 660, x + 13, 673), fill=c)
        write((x + 25, 655), caption, 20)
    write((476, 656), "底座转角取自连杆，相对首帧绕桌面 Z 轴计量。主手开度取自独立通道。", 18, MUTED)
    draw.rectangle((24, 701, WIDTH - 24, 704), fill="#30414e")
    draw.rectangle((24, 701, 24 + (WIDTH - 48) * elapsed / max(duration, 1e-6), 704), fill=BLUE)
    return canvas


def render(asset, trace, output, font):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fonts = {size: ImageFont.truetype(str(font), size) for size in (18, 20, 22, 34)}
    with np.load(trace, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    clock = data["time"] - data["time"][0]
    if len(clock) < 2 or not np.all(np.diff(clock) > 0):
        raise ValueError("A recording with increasing physics timestamps is required")
    yaws = base_yaws(data["links"], data["link_names"])
    fps = int(data["fps"])
    os.environ.setdefault("VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
    model = ModelView(asset, data["link_names"])
    try:
        with TemporaryDirectory(dir=output.parent) as tmp:
            encoded = Path(tmp) / "replay.mp4"
            command = [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{WIDTH}x{HEIGHT}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "19",
                "-preset",
                "fast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(encoded),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                # A delayed capture repeats the last actual sample at its proper presentation time.
                for t in np.arange(0, clock[-1] + 0.5 / fps, 1 / fps):
                    i = np.searchsorted(clock, t, side="right") - 1
                    scene = model.draw(data["links"][i])
                    frame = compose(
                        scene,
                        data["hands"][i],
                        data["follower"][i],
                        yaws[i],
                        data["label"][i],
                        data["following"][i],
                        min(t, clock[-1]),
                        clock[-1],
                        fonts,
                    )
                    encoder.stdin.write(frame.tobytes())
                encoder.stdin.close()
                if encoder.wait() != 0:
                    raise RuntimeError("FFmpeg failed to encode the X-Trainer video")
            os.link(encoded, output)
    finally:
        model.window.Finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", type=Path, default=Path("outputs/xtrainer/assets/x_trainer.usd"))
    parser.add_argument(
        "--font", type=Path, default=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    )
    args = parser.parse_args()
    render(args.asset, args.trace, args.output, args.font)
