"""Sample InterHuman clips and render GT | Ours as SMPL-X meshes."""
import os
import re
import subprocess
from argparse import Namespace

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import numpy as np
import pyrender
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image, ImageDraw, ImageFont

import models.mask_transformer.t2m_trans as trans
import models.vq.vqvae as vqvae
from data.body_model.body_model import BodyModel
from utils.preprocess import load_interhuman_motion
from utils.quaternion import qinv_np, qmul_np, qrot_np
from utils.rotation_conversions import matrix_to_axis_angle, rotation_6d_to_matrix
from utils.utils import MotionNormalizer, fixseed, process_motion_np, rigid_transform

DATA_ROOT = "./data/InterHuman"
INTERX_MOTION = "./data/InterX/processed/motions_norm/train"
INTERX_TEXT = "./data/InterX/processed/texts_processed"
OUT_DIR = "./results/visualization"
N_SAMPLES = 20
N_REPEATS = 2
N_PREVIEW = 5
SMPLX_PATH = "./data/body_model/smplx/SMPLX_NEUTRAL.npz"
WIN = 96
PANEL_W, PANEL_H = 760, 640
FPS = 20
FONT_ITALIC = "/usr/share/fonts/truetype/liberation2/LiberationSerif-BoldItalic.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf"
KEYWORDS = [
    ("handshake", ("handshake", "shake hands", "shaking hands")),
    ("hug", ("hug", "embrace")),
    ("dance", ("dance", "dancing")),
    ("bow", ("bow", "bowing")),
    ("highfive", ("high five", "high-five")),
    ("fight", ("punch", "kick", "fight")),
]
COLOR_A = np.array([0.76, 0.34, 0.38, 1.0])
COLOR_B = np.array([0.22, 0.52, 0.78, 1.0])


def prepare_pair(name):
    path1 = os.path.join(DATA_ROOT, "motions_processed", "person1", name + ".npy")
    path2 = os.path.join(DATA_ROOT, "motions_processed", "person2", name + ".npy")
    motion1, _ = load_interhuman_motion(path1, 16, swap=False)
    motion2, _ = load_interhuman_motion(path2, 16, swap=False)
    if motion1 is None:
        return None
    raw_len = motion1.shape[0]
    win = min(WIN + 1, raw_len)
    win = win - (win % 4)
    if win < 33:
        return None
    start = max(0, (raw_len - win) // 2)
    motion1 = motion1[start:start + win]
    motion2 = motion2[start:start + win]

    motion1_reset, root_quat_init1, root_pos_init1 = process_motion_np(motion1, 0.001, 0, n_joints=22)
    motion2_reset, root_quat_init2, root_pos_init2 = process_motion_np(motion2, 0.001, 0, n_joints=22)
    r_relative = qmul_np(root_quat_init2, qinv_np(root_quat_init1))
    angle = np.arctan2(r_relative[:, 2:3], r_relative[:, 0:1])
    xz = qrot_np(root_quat_init1, root_pos_init2 - root_pos_init1)[:, [0, 2]]
    relative = np.concatenate([angle, xz], axis=-1)[0]
    motion1_final = np.copy(motion1_reset)
    motion2_final = rigid_transform(relative, np.copy(motion2_reset))
    length = (motion1_final.shape[0] // 4) * 4
    return motion1_final[:length], motion2_final[:length]


def select_samples(n=N_SAMPLES, seed=10107):
    rng = np.random.RandomState(seed)
    ignore = set()
    ignore_path = os.path.join(DATA_ROOT, "split", "ignore_list.txt")
    if os.path.exists(ignore_path):
        ignore = {line.strip() for line in open(ignore_path) if line.strip()}
    test_ids = [line.strip() for line in open(os.path.join(DATA_ROOT, "split", "test.txt")) if line.strip()]
    rng.shuffle(test_ids)
    chosen = []
    for name in test_ids:
        if name in ignore:
            continue
        text_path = os.path.join(DATA_ROOT, "annots", name + ".txt")
        if not os.path.exists(text_path):
            continue
        text = open(text_path).readline().strip()
        if not text:
            continue
        pair = prepare_pair(name)
        if pair is None or pair[0].shape[0] < 48:
            continue
        chosen.append((name, text, pair))
        if len(chosen) >= n:
            break
    return chosen


def crop_window(length):
    win = min(WIN, length)
    win = win - (win % 4)
    if win < 32:
        return None, None
    start = max(0, (length - win) // 2)
    return start, win


def select_interx(n=N_SAMPLES, seed=10107):
    rng = np.random.RandomState(seed + 1)
    names = [os.path.splitext(f)[0] for f in os.listdir(INTERX_MOTION) if f.endswith(".npz")]
    rng.shuffle(names)
    chosen = []
    for name in names:
        text_path = os.path.join(INTERX_TEXT, name + ".txt")
        npz_path = os.path.join(INTERX_MOTION, name + ".npz")
        if not os.path.exists(text_path):
            continue
        text = open(text_path).readline().split("#")[0].strip()
        if not text:
            continue
        motion = np.load(npz_path, allow_pickle=True)["data"].item()["motion"].astype(np.float32)
        start, win = crop_window(motion.shape[0])
        if start is None:
            continue
        chosen.append((name, text, motion[start:start + win]))
        if len(chosen) >= n:
            break
    return chosen


def reformat_token(token, num_seq):
    return token[..., :num_seq].reshape(token.shape[0], -1)


def load_models(device, dataname):
    if dataname == "InterHuman":
        spec = dict(motion_dim=524, dist_dim=484, dim_joint=16, nb_joints=22, vq="./checkpoints/interh_vq_model.pth", trans="./checkpoints/interh_t2m_model.pth")
    elif dataname == "InterX":
        spec = dict(motion_dim=672, dist_dim=484, dim_joint=6, nb_joints=56, vq="./checkpoints/inter_x_vq_model.pth", trans="./checkpoints/inter_x_t2m_model.pth")
    else:
        raise ValueError(dataname)
    vq_opt = Namespace(
        dataname=dataname,
        motion_dim=spec["motion_dim"],
        dist_dim=spec["dist_dim"],
        dim_joint=spec["dim_joint"],
        nb_joints=spec["nb_joints"],
        nb_code=8192,
        code_dim=32,
        mu=0.99,
        output_emb_width=512,
        down_t=2,
        stride_t=2,
        width=512,
        depth=2,
        dilation_growth_rate=3,
        vq_act="relu",
        vq_norm=None,
        n_heads=8,
        ff_size=1024,
        num_quantizers=1,
        shared_codebook=False,
        quantize_dropout_prob=0.2,
    )
    net = vqvae.HumanVQVAE(vq_opt)
    ckpt = torch.load(spec["vq"], map_location="cpu")
    net.load_state_dict(ckpt["net"], strict=True)
    net.eval().to(device)
    for p in net.parameters():
        p.requires_grad = False

    model = trans.MaskTransformer(
        embed_dim=256,
        device=device,
        num_tokens=8192,
        cond_mode="text",
        latent_dim=768,
        ff_size=1024,
        num_layers=6,
        num_heads=12,
        dropout=0.2,
        clip_dim=768,
        cond_drop_prob=0.1,
        clip_version="ViT-L/14@336px",
    )
    ckpt = torch.load(spec["trans"], map_location="cpu")
    missing, unexpected = model.load_state_dict(ckpt["t2m_transformer"], strict=False)
    assert not unexpected
    assert all(k.startswith("clip_model.") for k in missing)
    model.eval().to(device)
    return net, model


@torch.no_grad()
def generate_once(net, model, text, length, normalizer, device):
    token_len = torch.tensor([length // 4], device=device, dtype=torch.long)
    m1_ids, m2_ids, dist_ids = model.generate(
        [text], token_len, timesteps=18, cond_scale=2, temperature=1, topk_filter_thres=0.9,
    )
    pred1, pred2 = net.decode(
        reformat_token(m1_ids, int(token_len.item())),
        reformat_token(m2_ids, int(token_len.item())),
        reformat_token(dist_ids, int(token_len.item())),
        length,
    )
    pred1 = normalizer.backward(pred1.cpu().numpy())[0, :length]
    pred2 = normalizer.backward(pred2.cpu().numpy())[0, :length]
    return pred1, pred2


def interhuman_rot6d_to_matrix(d6):
    """InterHuman stores the two 6D rows interleaved as (x1, y1, x2, y2, x3, y3)."""
    a1 = d6[..., [0, 2, 4]]
    a2 = d6[..., [1, 3, 5]]
    b1 = F.normalize(a1, dim=-1)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1)


def kabsch(pred, gt):
    """Rotation mapping pelvis-centered pred joints onto gt. pred/gt: (T, J, 3)."""
    pred_rel = pred - pred[:, :1]
    gt_rel = gt - gt[:, :1]
    cov = torch.einsum("tji,tjk->tik", pred_rel, gt_rel)
    u_mat, _, vh = torch.linalg.svd(cov)
    v_mat = vh.transpose(-1, -2)
    rot = v_mat @ u_mat.transpose(-1, -2)
    neg = torch.det(rot) < 0
    v_mat = v_mat.clone()
    v_mat[neg, :, -1] *= -1
    rot = v_mat @ u_mat.transpose(-1, -2)
    return rot


@torch.no_grad()
def motions_to_vertices(bm, motion, device):
    joints = torch.from_numpy(motion[:, :66].reshape(-1, 22, 3)).float().to(device)
    d6 = torch.from_numpy(motion[:, 132:258].reshape(-1, 21, 6)).float().to(device)
    body_aa = matrix_to_axis_angle(interhuman_rot6d_to_matrix(d6))
    frames = body_aa.shape[0]
    posed = bm(
        root_orient=torch.zeros(frames, 3, device=device),
        pose_body=body_aa.reshape(frames, -1),
    )
    pred_joints = posed.Jtr[:, :22]
    rot = kabsch(pred_joints, joints)
    pelvis = pred_joints[:, :1]
    verts = torch.einsum("tij,tvj->tvi", rot, posed.v - pelvis) + joints[:, :1]
    fitted = torch.einsum("tij,tvj->tvi", rot, pred_joints - pelvis) + joints[:, :1]
    err = (fitted - joints).norm(dim=-1).mean().item()
    return verts.cpu().numpy(), err


def _smplx_vertices(bm, root, body, hand, trans):
    frames = root.shape[0]
    out = bm(
        root_orient=root,
        pose_body=body.reshape(frames, -1),
        pose_hand=hand.reshape(frames, -1),
        trans=trans,
    )
    return out.v.detach().cpu().numpy()


@torch.no_grad()
def interx_aa_to_vertices(bm, motion, person, device):
    """Raw Inter-X motion is (T, 56, 6) with both people packed as axis-angle."""
    sl = slice(0, 3) if person == 0 else slice(3, 6)
    aa = torch.from_numpy(np.ascontiguousarray(motion[:, :, sl])).float().to(device)
    trans = aa[:, -1]
    pose = aa[:, :-1]
    return _smplx_vertices(bm, pose[:, 0], pose[:, 1:22], pose[:, 25:], trans)


@torch.no_grad()
def interx_rot6d_to_vertices(bm, feat, device):
    """Decoded Inter-X motion is one person, (T, 56, 6) rotation-6d plus translation."""
    d6 = torch.from_numpy(np.ascontiguousarray(feat.reshape(-1, 56, 6))).float().to(device)
    trans = d6[:, -1, :3]
    aa = matrix_to_axis_angle(rotation_6d_to_matrix(d6[:, :-1]))
    return _smplx_vertices(bm, aa[:, 0], aa[:, 1:22], aa[:, 25:], trans)


def ground_pair(v1, v2):
    floor = min(v1[:, :, 1].min(), v2[:, :, 1].min())
    return v1.copy() - np.array([0, floor, 0]), v2.copy() - np.array([0, floor, 0])


def look_at(eye, target, up=np.array([0.0, 1.0, 0.0])):
    forward = target - eye
    forward = forward / np.linalg.norm(forward)
    z_axis = -forward
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = eye
    return pose


def camera_for_sequence(v1, v2):
    """Side view perpendicular to the line between the two people."""
    c1 = v1.reshape(v1.shape[0], -1, 3).mean(axis=1)
    c2 = v2.reshape(v2.shape[0], -1, 3).mean(axis=1)
    axis = (c2 - c1)[:, [0, 2]].mean(axis=0)
    norm = np.linalg.norm(axis)
    axis = np.array([1.0, 0.0]) if norm < 1e-4 else axis / norm
    side = np.array([-axis[1], axis[0]])
    pts = np.concatenate([v1.reshape(-1, 3), v2.reshape(-1, 3)], axis=0)
    lo, hi = pts.min(0), pts.max(0)
    center = np.array([(lo[0] + hi[0]) * 0.5, lo[1] + 0.9, (lo[2] + hi[2]) * 0.5], dtype=np.float64)
    span = np.maximum(hi - lo, 0.4)
    dist = max(4.0, float(max(span[0], span[2]) * 1.05 + span[1] * 0.35))
    eye = center + np.array([side[0] * dist, dist * 0.14, side[1] * dist])
    return eye, center


def preview_indices(n, count=N_PREVIEW):
    if n <= count:
        return list(range(n))
    return [int(round(v)) for v in np.linspace(0, n - 1, count)]


def _view_basis(side):
    view = np.array([side[0], 0.14, side[1]], dtype=np.float64)
    view /= np.linalg.norm(view)
    right = np.cross(np.array([0.0, 1.0, 0.0]), view)
    right /= np.linalg.norm(right)
    up = np.cross(view, right)
    return view, right, up


def _range_overlap(a0, a1, b0, b1):
    inter = min(a1, b1) - max(a0, b0)
    if inter <= 0:
        return 0.0
    return inter / max(min(a1 - a0, b1 - b0), 1e-6)


def camera_for_frames(v1, v2, frame_ids):
    """Side view fitted to the chosen frames, with both bodies fully in frame."""
    c1 = v1[frame_ids].reshape(len(frame_ids), -1, 3).mean(axis=1)
    c2 = v2[frame_ids].reshape(len(frame_ids), -1, 3).mean(axis=1)
    axis = (c2 - c1).mean(axis=0)[[0, 2]]
    norm = np.linalg.norm(axis)
    axis = np.array([1.0, 0.0]) if norm < 1e-4 else axis / norm
    base = np.array([-axis[1], axis[0]])
    best_side, best_score = base, 1e9
    for deg in range(-40, 41, 10):
        ang = np.deg2rad(deg)
        side = np.array([
            [np.cos(ang), -np.sin(ang)],
            [np.sin(ang), np.cos(ang)],
        ]) @ base
        _, right, _ = _view_basis(side)
        score = 0.0
        for t in frame_ids:
            x1 = v1[t].reshape(-1, 3) @ right
            x2 = v2[t].reshape(-1, 3) @ right
            score += _range_overlap(x1.min(), x1.max(), x2.min(), x2.max())
        if score < best_score:
            best_score, best_side = score, side
    pts = np.concatenate([v1[frame_ids].reshape(-1, 3), v2[frame_ids].reshape(-1, 3)], axis=0)
    center = pts.mean(axis=0)
    center[1] = (pts[:, 1].min() + pts[:, 1].max()) * 0.5
    view, right, up = _view_basis(best_side)
    rel = pts - center
    yfov = np.pi / 4.5
    half_y = np.tan(yfov / 2.0)
    half_x = half_y * (PANEL_W / PANEL_H)
    margin = 1.28
    dist = max(
        3.2,
        float(np.max(rel @ view + np.abs(rel @ right) * margin / half_x)),
        float(np.max(rel @ view + np.abs(rel @ up) * margin / half_y)),
    )
    return center + view * dist, center


def platform_mesh(vert_list):
    pts = np.concatenate([v.reshape(-1, 3) for v in vert_list], axis=0)
    lo, hi = pts.min(0), pts.max(0)
    pad = 0.42
    sx = max(float(hi[0] - lo[0]) + 2 * pad, 1.7)
    sz = max(float(hi[2] - lo[2]) + 2 * pad, 1.7)
    thickness = 0.22
    box = trimesh.creation.box(extents=(sx, thickness, sz))
    box.apply_translation(((lo[0] + hi[0]) * 0.5, -thickness * 0.5, (lo[2] + hi[2]) * 0.5))
    box.visual.face_colors = [186, 186, 186, 255]
    return box


class MeshRenderer:
    def __init__(self, faces):
        self.faces = np.asarray(faces, dtype=np.int64)
        self.renderer = pyrender.OffscreenRenderer(PANEL_W, PANEL_H)
        self.materials = {
            "a": pyrender.MetallicRoughnessMaterial(baseColorFactor=COLOR_A, metallicFactor=0.0, roughnessFactor=0.55),
            "b": pyrender.MetallicRoughnessMaterial(baseColorFactor=COLOR_B, metallicFactor=0.0, roughnessFactor=0.55),
        }

    def close(self):
        self.renderer.delete()

    def render(self, v1, v2, eye, target, floor=None):
        scene = pyrender.Scene(bg_color=[255, 255, 255, 255], ambient_light=[0.38, 0.38, 0.38])
        if floor is not None:
            scene.add(pyrender.Mesh.from_trimesh(floor, smooth=False))
        for verts, key in ((v1, "a"), (v2, "b")):
            tri = trimesh.Trimesh(vertices=verts, faces=self.faces, process=False)
            scene.add(pyrender.Mesh.from_trimesh(tri, material=self.materials[key], smooth=True))
        cam = pyrender.PerspectiveCamera(yfov=np.pi / 4.5, aspectRatio=PANEL_W / PANEL_H)
        scene.add(cam, pose=look_at(eye, target))
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=2.4), pose=look_at(eye + np.array([0.6, 2.4, 0.4]), target))
        scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.2), pose=look_at(target + np.array([-2.5, 2.0, 1.5]), target))
        color, _ = self.renderer.render(scene)
        return color


def wrap_text(draw, text, font, max_width):
    words = text.split()
    lines, cur = [], ""
    for word in words:
        trial = word if not cur else cur + " " + word
        if draw.textlength(trial, font=font) <= max_width:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def fit_title(text, width):
    probe = ImageDraw.Draw(Image.new("RGB", (width, 8)))
    title = "Input Text: " + text
    font, lines = None, None
    for size in (34, 26, 22):
        font = ImageFont.truetype(FONT_ITALIC, size)
        lines = wrap_text(probe, title, font, width - 80)
        if len(lines) <= 3:
            break
    return font, lines


def title_block_height(font, lines):
    return max(96, (font.size + 6) * len(lines) + 28)


def draw_title(draw, font, lines, width, header):
    line_h = font.size + 6
    block_h = line_h * len(lines)
    y0 = (header - block_h) / 2
    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) / 2, y0 + i * line_h), line, font=font, fill=(0, 0, 0))


def compose_frame(gt, ours, text, frame_idx):
    """One timestep: input text, then the reference row, then the generated row."""
    del frame_idx
    panel_h, panel_w = gt.shape[:2]
    font, lines = fit_title(text, panel_w)
    header, gap = title_block_height(font, lines), 16
    height = header + panel_h + gap + panel_h
    if height % 2:
        height += 1
    canvas = np.full((height, panel_w, 3), 255, np.uint8)
    canvas[header:header + panel_h] = gt
    ours_y = header + panel_h + gap
    canvas[ours_y:ours_y + panel_h] = ours
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    draw_title(draw, font, lines, panel_w, header)
    return np.array(image)


def compose_sheet(gt_panels, ours_panels, text, indices, gap=36):
    """Preview: one row of GT frames, one row of generated frames."""
    gt_h, panel_w = gt_panels[0].shape[:2]
    ours_h = ours_panels[0].shape[0]
    n = len(gt_panels)
    width = panel_w * n + gap * (n - 1)
    font, lines = fit_title(text, width)
    header = title_block_height(font, lines)
    row_gap = 20
    height = header + gt_h + row_gap + ours_h
    if height % 2:
        height += 1
    if width % 2:
        width += 1
    canvas = np.full((height, width, 3), 255, np.uint8)
    ours_y = header + gt_h + row_gap

    def place(panels, y):
        panel_h = panels[0].shape[0]
        for i, panel in enumerate(panels):
            x = i * (panel_w + gap)
            canvas[y:y + panel_h, x:x + panel.shape[1]] = panel

    place(gt_panels, header)
    place(ours_panels, ours_y)
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    draw_title(draw, font, lines, width, header)
    return np.array(image)


def write_video(path, frames):
    height, width = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


def render_clip(renderer, path, title, gt_verts, ours_verts):
    gt1, gt2 = ground_pair(*gt_verts)
    ours1, ours2 = ground_pair(*ours_verts)
    frames = min(len(gt1), len(ours1))
    gt_eye, gt_target = camera_for_sequence(gt1, gt2)
    ours_eye, ours_target = camera_for_sequence(ours1, ours2)
    gt_floor = platform_mesh((gt1, gt2))
    ours_floor = platform_mesh((ours1, ours2))
    images = []
    for t in range(frames):
        gt_panel = renderer.render(gt1[t], gt2[t], gt_eye, gt_target, gt_floor)
        ours_panel = renderer.render(ours1[t], ours2[t], ours_eye, ours_target, ours_floor)
        images.append(compose_frame(gt_panel, ours_panel, title, t))
    write_video(path, images)

    preview = path.replace(".mp4", "_preview.png")
    save_preview(preview, title, gt1, gt2, ours1, ours2, renderer)
    return preview


def trim_row(panels, pad=40):
    """Drop empty margins shared by the row, leaving a border so bodies stay fully visible."""
    ink = np.zeros(panels[0].shape[:2], dtype=bool)
    for panel in panels:
        ink |= (panel < 248).any(axis=2)
    ys, xs = np.where(ink)
    if len(ys) == 0:
        return panels
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(panels[0].shape[0], int(ys.max()) + 1 + pad)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(panels[0].shape[1], int(xs.max()) + 1 + pad)
    return [panel[y0:y1, x0:x1] for panel in panels]


def match_width(rows):
    width = max(row[0].shape[1] for row in rows)
    matched = []
    for row in rows:
        if row[0].shape[1] == width:
            matched.append(row)
            continue
        padded = []
        for panel in row:
            canvas = np.full((panel.shape[0], width, 3), 255, np.uint8)
            x = (width - panel.shape[1]) // 2
            canvas[:, x:x + panel.shape[1]] = panel
            padded.append(canvas)
        matched.append(padded)
    return matched


def save_preview(path, title, gt1, gt2, ours1, ours2, renderer):
    frames = min(len(gt1), len(ours1))
    picks = preview_indices(frames, N_PREVIEW)
    gt_eye, gt_target = camera_for_frames(gt1, gt2, picks)
    ours_eye, ours_target = camera_for_frames(ours1, ours2, picks)
    gt_panels = [renderer.render(gt1[t], gt2[t], gt_eye, gt_target) for t in picks]
    ours_panels = [renderer.render(ours1[t], ours2[t], ours_eye, ours_target) for t in picks]
    gt_panels, ours_panels = match_width([trim_row(gt_panels), trim_row(ours_panels)])
    sheet = compose_sheet(gt_panels, ours_panels, title, picks)
    Image.fromarray(sheet).save(path)
    return path


def set_seed(seed):
    fixseed(seed)


def render_dataset(dataname, samples, device, bm, renderer, images_only=False):
    out_dir = os.path.join(OUT_DIR, dataname)
    os.makedirs(out_dir, exist_ok=True)
    normalizer = MotionNormalizer(dataname)
    net, model = load_models(device, dataname)
    lines = [f"# {dataname}: {len(samples)} samples x {N_REPEATS} random generations\n"]
    for i, (name, text, payload) in enumerate(samples):
        if dataname == "InterHuman":
            gt_motions = payload
            length = gt_motions[0].shape[0]
            gt_verts = [motions_to_vertices(bm, motion, device)[0] for motion in gt_motions]
        else:
            length = payload.shape[0]
            gt_verts = [interx_aa_to_vertices(bm, payload, person, device) for person in (0, 1)]
        for rep in range(N_REPEATS):
            set_seed(10107 + i * 100 + rep * 17)
            pred1, pred2 = generate_once(net, model, text, length, normalizer, device)
            if dataname == "InterHuman":
                ours_verts = [motions_to_vertices(bm, pred, device)[0] for pred in (pred1, pred2)]
            else:
                ours_verts = [interx_rot6d_to_vertices(bm, pred, device) for pred in (pred1, pred2)]
            safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
            out = os.path.join(out_dir, f"{i:02d}_{safe}_rep{rep}.mp4")
            if images_only:
                gt1, gt2 = ground_pair(*gt_verts)
                ours1, ours2 = ground_pair(*ours_verts)
                save_preview(out.replace(".mp4", "_preview.png"), text, gt1, gt2, ours1, ours2, renderer)
            else:
                render_clip(renderer, out, text, gt_verts, ours_verts)
            lines.append(f"{os.path.basename(out)}\n{name}\nrep {rep}\n{text}\n")
            print(f"saved {dataname} {i + 1}/{len(samples)} rep {rep}: {os.path.basename(out)}", flush=True)
    del net, model
    torch.cuda.empty_cache()
    with open(os.path.join(out_dir, "captions.txt"), "w") as f:
        f.write("\n".join(lines))


def load_caption_map(path):
    captions = {}
    lines = [line.rstrip("\n") for line in open(path)]
    i = 0
    while i < len(lines):
        if lines[i].endswith(".mp4") and i + 3 < len(lines):
            captions[lines[i]] = lines[i + 3]
            i += 4
        else:
            i += 1
    return captions


def read_video(path):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path,
    ], text=True).strip()
    width, height = [int(v) for v in probe.split("x")]
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    frame_size = width * height * 3
    count = len(raw) // frame_size
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(count, height, width, 3).copy()
    return frames


def _row_flags(image):
    peak = image.max(axis=2)
    dark = image.min(axis=2)
    text = (peak < 70).any(axis=1)
    body = ((dark < 245) & (peak >= 80)).any(axis=1)
    return body, text


def _clusters(mask, bridge=8):
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    groups = [[int(idx[0]), int(idx[0])]]
    for y in idx[1:]:
        y = int(y)
        if y - groups[-1][1] <= bridge:
            groups[-1][1] = y
        else:
            groups.append([y, y])
    return groups


def drop_label_rows(image, pad=32, row_gap=16):
    """Remove the GT / Ours / Frame Index bands, leaving the two motion rows."""
    body, text = _row_flags(image)
    clusters = _clusters(body)
    if len(clusters) < 2:
        return image
    clusters = sorted(clusters, key=lambda span: span[1] - span[0], reverse=True)[:2]
    clusters = sorted(clusters)
    height = image.shape[0]
    spans = []
    for start, end in clusters:
        top, grown = start, 0
        while top > 0 and grown < pad and not text[top - 1]:
            top -= 1
            grown += 1
        bottom, grown = end + 1, 0
        while bottom < height and grown < pad and not text[bottom]:
            bottom += 1
            grown += 1
        spans.append((top, bottom))
    pieces = [
        image[:spans[0][0]],
        image[spans[0][0]:spans[0][1]],
        np.full((row_gap, image.shape[1], 3), 255, np.uint8),
        image[spans[1][0]:spans[1][1]],
    ]
    out = np.concatenate(pieces, axis=0)
    if out.shape[0] % 2:
        out = np.vstack([out, np.full((1, out.shape[1], 3), 255, np.uint8)])
    return out


def drop_labels_existing(root=OUT_DIR):
    for folder in ("InterHuman", "InterX"):
        out_dir = os.path.join(root, folder)
        videos = sorted(name for name in os.listdir(out_dir) if name.endswith(".mp4"))
        for name in videos:
            path = os.path.join(out_dir, name)
            frames = read_video(path)
            cleaned = [drop_label_rows(frame) for frame in frames]
            tmp = path + ".tmp.mp4"
            write_video(tmp, cleaned)
            os.replace(tmp, path)
            preview = path.replace(".mp4", "_preview.png")
            if os.path.exists(preview):
                sheet = np.array(Image.open(preview).convert("RGB"))
                Image.fromarray(drop_label_rows(sheet)).save(preview)
            print(f"dropped labels {folder}/{name}", flush=True)


def reflow_existing(root=OUT_DIR):
    """Restack saved side-by-side clips into a GT row over an Ours row."""
    header, footer = 96, 58
    for folder in ("InterHuman", "InterX"):
        out_dir = os.path.join(root, folder)
        captions = load_caption_map(os.path.join(out_dir, "captions.txt"))
        videos = sorted(f for f in os.listdir(out_dir) if f.endswith(".mp4"))
        for name in videos:
            text = captions[name]
            frames = read_video(os.path.join(out_dir, name))
            _, height, width, _ = frames.shape
            panel_w = width // 2
            body_h = height - header - footer
            gt_panels, ours_panels, images = [], [], []
            for t, frame in enumerate(frames):
                body = frame[header:header + body_h]
                gt_panels.append(body[:, :panel_w])
                ours_panels.append(body[:, panel_w:])
                images.append(compose_frame(gt_panels[-1], ours_panels[-1], text, t))
            tmp = os.path.join(out_dir, name + ".tmp.mp4")
            write_video(tmp, images)
            os.replace(tmp, os.path.join(out_dir, name))
            picks = [0, len(frames) // 3, len(frames) - 1]
            sheet = compose_sheet(
                [gt_panels[t] for t in picks],
                [ours_panels[t] for t in picks],
                text,
                picks,
            )
            Image.fromarray(sheet).save(os.path.join(out_dir, name.replace(".mp4", "_preview.png")))
            print(f"reflowed {folder}/{name}", flush=True)


def existing_interx_samples():
    """Keep the clips already saved as videos, in their original order."""
    out_dir = os.path.join(OUT_DIR, "InterX")
    found = {}
    for filename in os.listdir(out_dir):
        match = re.match(r"(\d+)_([A-Za-z0-9]+)_rep\d+\.mp4$", filename)
        if match:
            found[int(match.group(1))] = match.group(2)
    samples = []
    for idx in sorted(found):
        name = found[idx]
        text = open(os.path.join(INTERX_TEXT, name + ".txt")).readline().split("#")[0].strip()
        motion = np.load(os.path.join(INTERX_MOTION, name + ".npz"), allow_pickle=True)["data"].item()["motion"].astype(np.float32)
        start, win = crop_window(motion.shape[0])
        samples.append((name, text, motion[start:start + win]))
    return samples


def refresh_previews():
    device = torch.device("cuda:0")
    interh = select_samples(N_SAMPLES)
    interx = existing_interx_samples()
    bm = BodyModel(SMPLX_PATH, num_betas=10).to(device)
    bm.eval()
    renderer = MeshRenderer(bm.f.detach().cpu().numpy())
    try:
        render_dataset("InterHuman", interh, device, bm, renderer, images_only=True)
        render_dataset("InterX", interx, device, bm, renderer, images_only=True)
    finally:
        renderer.close()


def main():
    device = torch.device("cuda:0")
    interh = select_samples(N_SAMPLES)
    interx = select_interx(N_SAMPLES)
    if len(interh) < N_SAMPLES or len(interx) < N_SAMPLES:
        raise RuntimeError(f"Not enough clips: InterHuman {len(interh)}, InterX {len(interx)}")
    print(f"InterHuman {len(interh)}, InterX {len(interx)}, repeats {N_REPEATS}", flush=True)
    bm = BodyModel(SMPLX_PATH, num_betas=10).to(device)
    bm.eval()
    renderer = MeshRenderer(bm.f.detach().cpu().numpy())
    try:
        render_dataset("InterHuman", interh, device, bm, renderer)
        render_dataset("InterX", interx, device, bm, renderer)
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
