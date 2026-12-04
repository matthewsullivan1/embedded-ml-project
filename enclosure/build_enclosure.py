"""Parametric CAD builder for the XIAO ESP32S3 Sense lavalier mic enclosure.

Generates Concept 1 (Soft Kawaii Pebble) enclosure parts sized for the
Seeed Studio XIAO ESP32S3 Sense with the detachable camera removed, USB Type-C
power/data access, an optional 10 mm coin vibration motor bay, and a rear
recessed mount for a flat metal alligator clip.

Exports Autodesk-compatible STEP assemblies and individual STEP solids under
``enclosure/cad/`` as well as print-oriented watertight STL meshes under
``enclosure/stl/``, then verifies zero solid interference and watertightness.
"""

from __future__ import annotations

import math
from pathlib import Path

from build123d import (
    Align,
    Axis,
    Box,
    BuildPart,
    BuildSketch,
    Color,
    Compound,
    Cylinder,
    Locations,
    Mode,
    Rectangle,
    RectangleRounded,
    Rot,
    Shape,
    SlotOverall,
    chamfer,
    export_step,
    export_stl,
    extrude,
    fillet,
    import_step,
)
import trimesh

# ---------------------------------------------------------------------------
# Parametric Dimensions (all values in millimeters)
# ---------------------------------------------------------------------------

# Outer envelope (Concept 1 rounded squircle)
OUTER_WIDTH = 40.0
OUTER_HEIGHT = 40.0
OUTER_DEPTH = 16.0
OUTER_CORNER_R = 12.0
OUTER_EDGE_FILLET = 3.2

# Wall & floor thicknesses
WALL_THICKNESS = 2.2
FRONT_WALL_THICKNESS = 2.0
BACK_FLOOR_THICKNESS = 2.4

# Shell split & tongue-and-groove perimeter lip
SPLIT_Z = 9.5
LIP_HEIGHT = 1.5
FRONT_SKIRT_THICKNESS = 1.0
LIP_RADIAL_CLEARANCE = 0.20
BACK_TONGUE_THICKNESS = (
    WALL_THICKNESS - FRONT_SKIRT_THICKNESS - LIP_RADIAL_CLEARANCE
)
BACK_TONGUE_AXIAL_CLEARANCE = 0.20
USB_LIP_BREAK_HALF_W = 7.8

# XIAO ESP32S3 Sense hardware (camera removed)
PCB_W = 17.8
PCB_L = 21.0
PCB_BASE_THICKNESS = 1.6
SENSE_STACK_HEIGHT = 9.5  # Base PCB bottom to Sense top without camera
PCB_XY_CLEARANCE = 0.25
PCB_CENTER_Y = -5.75  # Pocket spans Y in [-16.5, +5.0]
RAIL_HEIGHT = 0.6
RAIL_WIDTH = 2.0
RAIL_OFFSET_X = 7.2
PCB_Z_BOTTOM = BACK_FLOOR_THICKNESS + RAIL_HEIGHT  # 3.0 mm
PCB_RIB_TOP_Z = 6.0
PCB_RIB_THICKNESS = 1.2

# USB Type-C bottom cutout (-Y wall)
USBC_CENTER_Z = PCB_Z_BOTTOM + PCB_BASE_THICKNESS + 1.6  # 6.2 mm
USBC_SLOT_W = 10.4
USBC_SLOT_H = 4.6
USBC_RECESS_W = 13.2
USBC_RECESS_H = 7.2
USBC_RECESS_DEPTH = 1.4

# Optional coin ERM vibration motor bay (+Y cavity)
MOTOR_DIAMETER = 10.0
MOTOR_HEIGHT = 3.0
MOTOR_POCKET_ID = 10.4
MOTOR_WALL_OD = 12.4
MOTOR_CENTER_Y = 11.8  # Merges 0.2 mm into +Y inner wall to avoid tangent edge
MOTOR_WALL_TOP_Z = 5.6
MOTOR_WIRE_SLOT_W = 2.8

# Fastener bosses (two flush rear M2 screws)
SCREW_BOSS_X = 13.6
SCREW_BOSS_Y = -2.0
SCREW_BOSS_OD = 5.4
SCREW_THROUGH_D = 2.2
SCREW_CBORE_D = 4.4
SCREW_CBORE_DEPTH = 2.2
SCREW_PILOT_D = 1.75
SCREW_PILOT_DEPTH = 5.0
SCREW_BOSS_GAP = 0.2

# Concept 1 cream accent ring & smiling mic perforations
RING_GROOVE_OUTER = 31.6
RING_GROOVE_OUTER_R = 7.8
RING_GROOVE_INNER = 28.8
RING_GROOVE_INNER_R = 6.4
RING_GROOVE_DEPTH = 1.0
RING_PART_CLEARANCE = 0.15
RING_PART_HEIGHT = 1.25
RING_TOP_CHAMFER = 0.20

MIC_HOLE_D = 1.0
EYE_X = 6.5
EYE_Y = 2.0
EYE_RING_R = 2.0
SMILE_CENTER_Y = 1.8
SMILE_R = 7.2
SMILE_COUNT = 7
SMILE_ANGLES_DEG = [-135.0 + 15.0 * i for i in range(SMILE_COUNT)]

# Front inner hold-down pads (keep Sense stack seated without blocking mic)
HOLDDOWN_Z_BOTTOM = PCB_Z_BOTTOM + SENSE_STACK_HEIGHT + 0.2  # 12.7 mm
HOLDDOWN_PADS = [
    (-3.2, 4.1, 1.8, 1.2),
    (3.2, 4.1, 1.8, 1.2),
    (-7.8, -13.5, 1.8, 2.0),
    (7.8, -13.5, 1.8, 2.0),
]

# Rear metal alligator clip mount & printable bridge retainer
CLIP_CHANNEL_W = 7.4
CLIP_CHANNEL_L = 26.0
CLIP_BACK_RECESS_DEPTH = 1.0
CLIP_BRIDGE_W = 14.4
CLIP_BRIDGE_L = 17.0
CLIP_BRIDGE_H = 2.4
CLIP_BRIDGE_RELIEF_DEPTH = 0.4
CLIP_BRIDGE_CORNER_R = 1.8
CLIP_BRIDGE_OUTER_FILLET = 0.5
CLIP_PEG_X = 5.6
CLIP_PEG_Y = 5.5
CLIP_PEG_D = 2.0
CLIP_PEG_H = 1.0
CLIP_SOCKET_D = 2.3
CLIP_SOCKET_DEPTH = 1.2
CLIP_RIVET_HOLE_D = 3.2


def _squircle_prism(
    width: float,
    height: float,
    corner_r: float,
    z_min: float,
    z_max: float,
) -> Shape:
    """Return a solid rounded-rectangle prism spanning [z_min, z_max]."""
    with BuildPart() as bp:
        with BuildSketch() as sk:
            RectangleRounded(width, height, corner_r)
        extrude(sk.sketch, amount=z_max - z_min)
    return bp.part.translate((0, 0, z_min))


def _outer_envelope() -> Shape:
    """Build the filleted Concept 1 rounded-squircle outer solid."""
    body = _squircle_prism(
        OUTER_WIDTH, OUTER_HEIGHT, OUTER_CORNER_R, 0.0, OUTER_DEPTH
    )
    top_edges = body.edges().group_by(Axis.Z)[-1]
    bottom_edges = body.edges().group_by(Axis.Z)[0]
    return fillet(top_edges + bottom_edges, radius=OUTER_EDGE_FILLET)


def _inner_cavity() -> Shape:
    """Build the interior cavity solid spanning [BACK_FLOOR_THICKNESS, Z_front_in]."""
    inner_w = OUTER_WIDTH - 2.0 * WALL_THICKNESS
    inner_h = OUTER_HEIGHT - 2.0 * WALL_THICKNESS
    inner_r = OUTER_CORNER_R - WALL_THICKNESS
    z_top = OUTER_DEPTH - FRONT_WALL_THICKNESS
    return _squircle_prism(inner_w, inner_h, inner_r, BACK_FLOOR_THICKNESS, z_top)


def _usbc_cutouts() -> Shape:
    """Build the USB-C through-slot and outer cable-overmold counterbore."""
    y_outer = -OUTER_HEIGHT / 2.0
    y_inner = y_outer + WALL_THICKNESS

    with BuildPart() as bp:
        # Through-slot cutting from well outside through the inner wall
        with BuildSketch() as sk_slot:
            SlotOverall(USBC_SLOT_W, USBC_SLOT_H)
        slot_solid = extrude(sk_slot.sketch, amount=WALL_THICKNESS + 2.5)
        slot_solid = (
            slot_solid.rotate(Axis.X, 90)
            .translate((0, y_inner + 0.8, USBC_CENTER_Z))
        )

        # Outer overmold counterbore recess into the -Y wall
        with BuildSketch() as sk_rec:
            SlotOverall(USBC_RECESS_W, USBC_RECESS_H)
        rec_solid = extrude(sk_rec.sketch, amount=USBC_RECESS_DEPTH + 1.0)
        rec_solid = (
            rec_solid.rotate(Axis.X, 90)
            .translate((0, y_outer + USBC_RECESS_DEPTH, USBC_CENTER_Z))
        )
        return slot_solid + rec_solid


def _lip_cut_for_usb() -> Shape:
    """Volume on the -Y wall kept flat at SPLIT_Z for USB-C clearance."""
    return (
        Box(
            USB_LIP_BREAK_HALF_W * 2.0,
            WALL_THICKNESS + 2.0,
            LIP_HEIGHT + 1.0,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
        .translate((0, -OUTER_HEIGHT / 2.0 + WALL_THICKNESS / 2.0, SPLIT_Z - 0.5))
    )


def build_back_shell() -> Shape:
    """Build the rear shell containing the PCB cradle, motor bay, and clip recess."""
    shell = _outer_envelope() - _inner_cavity()

    # Keep only Z <= SPLIT_Z, then add the perimeter alignment tongue
    keep_lower = Box(
        OUTER_WIDTH + 4.0,
        OUTER_HEIGHT + 4.0,
        SPLIT_Z + 1.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).translate((0, 0, -1.0))
    back = shell & keep_lower

    # Inner back tongue from SPLIT_Z to SPLIT_Z + LIP_HEIGHT - axial clearance
    inner_w = OUTER_WIDTH - 2.0 * WALL_THICKNESS
    inner_h = OUTER_HEIGHT - 2.0 * WALL_THICKNESS
    inner_r = OUTER_CORNER_R - WALL_THICKNESS
    tongue_outer_w = inner_w + 2.0 * BACK_TONGUE_THICKNESS
    tongue_outer_h = inner_h + 2.0 * BACK_TONGUE_THICKNESS
    tongue_outer_r = inner_r + BACK_TONGUE_THICKNESS
    tongue_z_top = SPLIT_Z + LIP_HEIGHT - BACK_TONGUE_AXIAL_CLEARANCE

    tongue = _squircle_prism(
        tongue_outer_w, tongue_outer_h, tongue_outer_r, SPLIT_Z, tongue_z_top
    ) - _squircle_prism(inner_w, inner_h, inner_r, SPLIT_Z - 0.1, tongue_z_top + 0.1)
    tongue = tongue - _lip_cut_for_usb()
    back = back + tongue

    # XIAO ESP32S3 support rails (Z = 2.4 .. 3.0)
    pocket_w = PCB_W + 2.0 * PCB_XY_CLEARANCE
    pocket_l = PCB_L + 2.0 * PCB_XY_CLEARANCE
    y_min = PCB_CENTER_Y - pocket_l / 2.0
    y_max = PCB_CENTER_Y + pocket_l / 2.0

    for sign in (-1.0, 1.0):
        rail = Box(
            RAIL_WIDTH,
            pocket_l - 2.0,
            RAIL_HEIGHT,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        ).translate((sign * RAIL_OFFSET_X, PCB_CENTER_Y, BACK_FLOOR_THICKNESS))
        back = back + rail

    # Perimeter PCB cradle ribs with side wire gaps, USB-C gap, and motor wire gap
    rib_h = PCB_RIB_TOP_Z - BACK_FLOOR_THICKNESS
    corner_span = 4.6
    # Four corner ribs along X edges
    for sx in (-1.0, 1.0):
        x_rib = sx * (pocket_w / 2.0 + PCB_RIB_THICKNESS / 2.0)
        for y_seg in (y_min + corner_span / 2.0, y_max - corner_span / 2.0):
            rib = Box(
                PCB_RIB_THICKNESS,
                corner_span,
                rib_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            ).translate((x_rib, y_seg, BACK_FLOOR_THICKNESS))
            back = back + rib

    # Corner ribs along -Y and +Y edges (open in middle for USB-C and motor wires)
    y_end_span = 3.2
    for sy_end, y_pos in (
        (-1.0, y_min - PCB_RIB_THICKNESS / 2.0),
        (1.0, y_max + PCB_RIB_THICKNESS / 2.0),
    ):
        for sx in (-1.0, 1.0):
            x_end = sx * (pocket_w / 2.0 - y_end_span / 2.0 + PCB_RIB_THICKNESS)
            rib = Box(
                y_end_span,
                PCB_RIB_THICKNESS,
                rib_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            ).translate((x_end, y_pos, BACK_FLOOR_THICKNESS))
            back = back + rib

    # Coin vibration motor retaining ring with -Y wire exit slot
    motor_h = MOTOR_WALL_TOP_Z - BACK_FLOOR_THICKNESS
    motor_outer = (
        Cylinder(
            radius=MOTOR_WALL_OD / 2.0,
            height=motor_h,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
        .translate((0, MOTOR_CENTER_Y, BACK_FLOOR_THICKNESS))
    )
    motor_inner = (
        Cylinder(
            radius=MOTOR_POCKET_ID / 2.0,
            height=motor_h + 0.4,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
        .translate((0, MOTOR_CENTER_Y, BACK_FLOOR_THICKNESS - 0.1))
    )
    motor_wire_slot = (
        Box(
            MOTOR_WIRE_SLOT_W,
            MOTOR_WALL_OD / 2.0 + 1.0,
            motor_h + 0.4,
            align=(Align.CENTER, Align.MAX, Align.MIN),
        )
        .translate((0, MOTOR_CENTER_Y, BACK_FLOOR_THICKNESS - 0.1))
    )
    back = back + (motor_outer - motor_inner - motor_wire_slot)

    # Two rear screw bosses with outer counterbores
    boss_top_z = SPLIT_Z - 0.3
    for sx in (-1.0, 1.0):
        bx = sx * SCREW_BOSS_X
        boss = (
            Cylinder(
                radius=SCREW_BOSS_OD / 2.0,
                height=boss_top_z - BACK_FLOOR_THICKNESS,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
            .translate((bx, SCREW_BOSS_Y, BACK_FLOOR_THICKNESS))
        )
        back = back + boss

    for sx in (-1.0, 1.0):
        bx = sx * SCREW_BOSS_X
        through = (
            Cylinder(
                radius=SCREW_THROUGH_D / 2.0,
                height=boss_top_z + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
            .translate((bx, SCREW_BOSS_Y, -0.5))
        )
        cbore = (
            Cylinder(
                radius=SCREW_CBORE_D / 2.0,
                height=SCREW_CBORE_DEPTH + 0.2,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
            .translate((bx, SCREW_BOSS_Y, -0.2))
        )
        back = back - through - cbore

    # Rear alligator clip channel & four locating sockets (on Z = 0 face)
    clip_channel = (
        Box(
            CLIP_CHANNEL_W,
            CLIP_CHANNEL_L,
            CLIP_BACK_RECESS_DEPTH + 0.2,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
        .translate((0, 0, -0.2))
    )
    back = back - clip_channel

    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            socket = (
                Cylinder(
                    radius=CLIP_SOCKET_D / 2.0,
                    height=CLIP_SOCKET_DEPTH + 0.2,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                )
                .translate((sx * CLIP_PEG_X, sy * CLIP_PEG_Y, -0.2))
            )
            back = back - socket

    # USB-C slot and counterbore
    back = back - _usbc_cutouts()
    return back


def build_front_shell() -> Shape:
    """Build the front shell with perimeter skirt, cream ring groove, and smile holes."""
    shell = _outer_envelope() - _inner_cavity()

    # Keep Z >= SPLIT_Z
    keep_upper = Box(
        OUTER_WIDTH + 4.0,
        OUTER_HEIGHT + 4.0,
        OUTER_DEPTH - SPLIT_Z + 2.0,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).translate((0, 0, SPLIT_Z))
    front = shell & keep_upper

    # Remove inner wall step between SPLIT_Z and SPLIT_Z + LIP_HEIGHT to create skirt
    inner_w = OUTER_WIDTH - 2.0 * WALL_THICKNESS
    inner_h = OUTER_HEIGHT - 2.0 * WALL_THICKNESS
    skirt_inner_w = OUTER_WIDTH - 2.0 * FRONT_SKIRT_THICKNESS
    skirt_inner_h = OUTER_HEIGHT - 2.0 * FRONT_SKIRT_THICKNESS
    skirt_inner_r = OUTER_CORNER_R - FRONT_SKIRT_THICKNESS

    skirt_cut = _squircle_prism(
        skirt_inner_w,
        skirt_inner_h,
        skirt_inner_r,
        SPLIT_Z - 0.1,
        SPLIT_Z + LIP_HEIGHT,
    )
    # Preserve full wall thickness across the USB-C break region
    skirt_cut = skirt_cut - _lip_cut_for_usb()
    front = front - skirt_cut

    # Front screw bosses (stop 0.2 mm above back bosses so joint clamps cleanly)
    front_inner_z = OUTER_DEPTH - FRONT_WALL_THICKNESS
    front_boss_bottom_z = SPLIT_Z - 0.3 + SCREW_BOSS_GAP  # 9.4 mm
    for sx in (-1.0, 1.0):
        bx = sx * SCREW_BOSS_X
        boss = (
            Cylinder(
                radius=SCREW_BOSS_OD / 2.0,
                height=front_inner_z - front_boss_bottom_z,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
            .translate((bx, SCREW_BOSS_Y, front_boss_bottom_z))
        )
        pilot = (
            Cylinder(
                radius=SCREW_PILOT_D / 2.0,
                height=SCREW_PILOT_DEPTH + 0.2,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
            .translate((bx, SCREW_BOSS_Y, front_boss_bottom_z - 0.2))
        )
        front = front + boss - pilot

    # Gentle hold-down pads on inner front face to prevent vertical board rattle
    for px, py, pw, ph in HOLDDOWN_PADS:
        pad = Box(
            pw,
            ph,
            front_inner_z - HOLDDOWN_Z_BOTTOM,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        ).translate((px, py, HOLDDOWN_Z_BOTTOM))
        front = front + pad

    # Recessed front accent ring groove (Z = 15.0 .. 16.0)
    groove_z = OUTER_DEPTH - RING_GROOVE_DEPTH
    groove = _squircle_prism(
        RING_GROOVE_OUTER,
        RING_GROOVE_OUTER,
        RING_GROOVE_OUTER_R,
        groove_z,
        OUTER_DEPTH + 0.2,
    ) - _squircle_prism(
        RING_GROOVE_INNER,
        RING_GROOVE_INNER,
        RING_GROOVE_INNER_R,
        groove_z - 0.1,
        OUTER_DEPTH + 0.3,
    )
    front = front - groove

    # Smiling-face acoustic perforations through front wall
    hole_pts: list[tuple[float, float]] = []
    for sx in (-1.0, 1.0):
        cx = sx * EYE_X
        hole_pts.append((cx, EYE_Y))
        for k in range(6):
            ang = math.radians(60.0 * k)
            hole_pts.append(
                (cx + EYE_RING_R * math.cos(ang), EYE_Y + EYE_RING_R * math.sin(ang))
            )
    for deg in SMILE_ANGLES_DEG:
        ang = math.radians(deg)
        hole_pts.append(
            (SMILE_R * math.cos(ang), SMILE_CENTER_Y + SMILE_R * math.sin(ang))
        )

    with BuildPart() as holes_bp:
        with Locations(hole_pts):
            Cylinder(
                radius=MIC_HOLE_D / 2.0,
                height=FRONT_WALL_THICKNESS + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
    front = front - holes_bp.part.translate((0, 0, front_inner_z - 0.5))

    # USB-C upper counterbore edge clearance
    front = front - _usbc_cutouts()
    return front


def build_accent_ring() -> Shape:
    """Build the press-fit Concept 1 cream accent ring for the front groove."""
    z_base = OUTER_DEPTH - RING_GROOVE_DEPTH
    ring_outer = RING_GROOVE_OUTER - 2.0 * RING_PART_CLEARANCE
    ring_outer_r = RING_GROOVE_OUTER_R - RING_PART_CLEARANCE
    ring_inner = RING_GROOVE_INNER + 2.0 * RING_PART_CLEARANCE
    ring_inner_r = RING_GROOVE_INNER_R + RING_PART_CLEARANCE

    ring = _squircle_prism(
        ring_outer, ring_outer, ring_outer_r, z_base, z_base + RING_PART_HEIGHT
    ) - _squircle_prism(
        ring_inner,
        ring_inner,
        ring_inner_r,
        z_base - 0.1,
        z_base + RING_PART_HEIGHT + 0.1,
    )
    top_edges = ring.edges().group_by(Axis.Z)[-1]
    return chamfer(top_edges, length=RING_TOP_CHAMFER)


def build_clip_bridge() -> Shape:
    """Build the rear retainer bridge that captures a 6.5-7.0 mm metal clip."""
    # Main body spans Z in [-CLIP_BRIDGE_H, 0.0]
    body = _squircle_prism(
        CLIP_BRIDGE_W,
        CLIP_BRIDGE_L,
        CLIP_BRIDGE_CORNER_R,
        -CLIP_BRIDGE_H,
        0.0,
    )
    bottom_edges = body.edges().group_by(Axis.Z)[0]
    body = fillet(bottom_edges, radius=CLIP_BRIDGE_OUTER_FILLET)

    # Underside 0.4 mm channel relief (Z in [-0.4, 0.0]) -> 1.4 mm total slot
    relief = Box(
        CLIP_CHANNEL_W,
        CLIP_BRIDGE_L + 1.0,
        CLIP_BRIDGE_RELIEF_DEPTH + 0.1,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).translate((0, 0, -CLIP_BRIDGE_RELIEF_DEPTH))
    body = body - relief

    # Four locating pegs protruding into back shell sockets (Z in [0.0, 1.0])
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            peg = (
                Cylinder(
                    radius=CLIP_PEG_D / 2.0,
                    height=CLIP_PEG_H,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                )
                .translate((sx * CLIP_PEG_X, sy * CLIP_PEG_Y, 0.0))
            )
            body = body + peg

    # Central adhesive / rivet access port
    rivet_hole = (
        Cylinder(
            radius=CLIP_RIVET_HOLE_D / 2.0,
            height=CLIP_BRIDGE_H + 0.6,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
        .translate((0, 0, -CLIP_BRIDGE_H - 0.3))
    )
    return body - rivet_hole


def build_xiao_reference() -> Shape:
    """Build a simplified reference solid for the XIAO ESP32S3 Sense (no camera)."""
    base_pcb = Box(
        PCB_W,
        PCB_L,
        PCB_BASE_THICKNESS,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).translate((0, PCB_CENTER_Y, PCB_Z_BOTTOM))

    # USB-C receptacle overhanging -Y edge by ~1.3 mm
    usbc_z = PCB_Z_BOTTOM + PCB_BASE_THICKNESS
    usbc_y_front = PCB_CENTER_Y - PCB_L / 2.0 - 1.3
    usbc_shell = Box(
        8.94,
        7.35,
        3.16,
        align=(Align.CENTER, Align.MIN, Align.MIN),
    ).translate((0, usbc_y_front, usbc_z))

    # ESP32-S3 RF module / components on base board
    rf_can = Box(
        12.5,
        11.0,
        2.5,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).translate((0, PCB_CENTER_Y + 2.0, usbc_z))

    # B2B spacer + Sense expansion board (top at PCB_Z_BOTTOM + SENSE_STACK_HEIGHT)
    b2b_spacer = Box(
        10.0,
        14.0,
        3.6,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).translate((0, PCB_CENTER_Y + 0.5, usbc_z + 2.5))

    sense_pcb_z = PCB_Z_BOTTOM + SENSE_STACK_HEIGHT - 1.8
    sense_pcb = Box(
        PCB_W,
        PCB_L,
        1.8,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).translate((0, PCB_CENTER_Y, sense_pcb_z))

    return base_pcb + usbc_shell + rf_can + b2b_spacer + sense_pcb


def build_coin_motor_reference() -> Shape:
    """Build a reference solid for a standard Ø10 x 3 mm coin vibration motor."""
    return Cylinder(
        radius=MOTOR_DIAMETER / 2.0,
        height=MOTOR_HEIGHT,
        align=(Align.CENTER, Align.CENTER, Align.MIN),
    ).translate((0, MOTOR_CENTER_Y, BACK_FLOOR_THICKNESS))


def verify_geometry(
    enclosure_parts: dict[str, Shape],
    hardware_refs: dict[str, Shape],
    cad_dir: Path,
    stl_dir: Path,
) -> None:
    """Assert valid solids, zero pairwise interference, and watertight STLs."""
    all_bodies = {**enclosure_parts, **hardware_refs}

    for name, solid in all_bodies.items():
        assert solid.is_valid, f"{name} is not a valid BRep solid"
        assert solid.volume > 0.0, f"{name} has non-positive volume: {solid.volume}"

    names = list(all_bodies.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            inter = all_bodies[a_name] & all_bodies[b_name]
            vol = inter.volume if inter is not None else 0.0
            assert vol < 1e-3, (
                f"Interference detected between {a_name} and {b_name}: {vol:.4f} mm^3"
            )

    for name in enclosure_parts:
        step_path = cad_dir / f"{name}.step"
        reimported = import_step(step_path)
        assert reimported.volume > 0.0, f"Re-imported STEP invalid: {step_path}"

        stl_path = stl_dir / f"{name}.stl"
        mesh = trimesh.load_mesh(stl_path)
        assert mesh.is_watertight, f"STL not watertight: {stl_path}"
        assert mesh.is_volume, f"STL does not bound a valid volume: {stl_path}"
        bounds = mesh.bounds
        assert abs(bounds[0][2]) < 1e-3, (
            f"Print-oriented STL {name} does not sit on Z=0 (z_min={bounds[0][2]:.4f})"
        )

    for asm_name in ("lav_mic_assembly.step", "lav_mic_assembly_with_hardware_ref.step"):
        asm = import_step(cad_dir / asm_name)
        assert asm.volume > 0.0, f"Assembly STEP invalid: {asm_name}"


def _orient_for_printing(enclosure_parts: dict[str, Shape]) -> dict[str, Shape]:
    """Orient each shell flat on Z = 0 for support-free FDM printing."""
    front = enclosure_parts["front_shell"].rotate(Axis.X, 180.0).translate(
        (0, 0, OUTER_DEPTH)
    )
    back = enclosure_parts["back_shell"]
    ring = enclosure_parts["accent_ring"].translate(
        (0, 0, -(OUTER_DEPTH - RING_GROOVE_DEPTH))
    )
    clip = enclosure_parts["clip_bridge"].translate((0, 0, CLIP_BRIDGE_H))
    return {
        "front_shell": front,
        "back_shell": back,
        "accent_ring": ring,
        "clip_bridge": clip,
    }


def main() -> None:
    """Build parts, export STEP and STL deliverables, and run geometry checks."""
    out_root = Path(__file__).resolve().parent
    cad_dir = out_root / "cad"
    stl_dir = out_root / "stl"
    cad_dir.mkdir(parents=True, exist_ok=True)
    stl_dir.mkdir(parents=True, exist_ok=True)

    front = build_front_shell()
    front.label = "front_shell"
    front.color = Color(0.76, 0.70, 0.89)

    back = build_back_shell()
    back.label = "back_shell"
    back.color = Color(0.72, 0.66, 0.86)

    ring = build_accent_ring()
    ring.label = "accent_ring"
    ring.color = Color(0.95, 0.92, 0.84)

    clip = build_clip_bridge()
    clip.label = "clip_bridge"
    clip.color = Color(0.32, 0.33, 0.38)

    xiao_ref = build_xiao_reference()
    xiao_ref.label = "xiao_esp32s3_sense_ref"
    xiao_ref.color = Color(0.18, 0.45, 0.28)

    motor_ref = build_coin_motor_reference()
    motor_ref.label = "coin_motor_10x3_ref"
    motor_ref.color = Color(0.75, 0.77, 0.80)

    enclosure_parts = {
        "front_shell": front,
        "back_shell": back,
        "accent_ring": ring,
        "clip_bridge": clip,
    }
    hardware_refs = {
        "xiao_esp32s3_sense_ref": xiao_ref,
        "coin_motor_10x3_ref": motor_ref,
    }

    # Export individual STEP files (assembled coordinates)
    for name, part in enclosure_parts.items():
        export_step(part, cad_dir / f"{name}.step")

    # Export multi-body STEP assemblies
    asm = Compound(children=list(enclosure_parts.values()))
    asm.label = "lav_mic_enclosure_assembly"
    export_step(asm, cad_dir / "lav_mic_assembly.step")

    asm_ref = Compound(
        children=list(enclosure_parts.values()) + list(hardware_refs.values())
    )
    asm_ref.label = "lav_mic_enclosure_with_hardware_ref"
    export_step(asm_ref, cad_dir / "lav_mic_assembly_with_hardware_ref.step")

    # Export support-free print-oriented STLs
    printable = _orient_for_printing(enclosure_parts)
    for name, part in printable.items():
        export_stl(
            part,
            stl_dir / f"{name}.stl",
            tolerance=0.002,
            angular_tolerance=0.1,
        )

    verify_geometry(enclosure_parts, hardware_refs, cad_dir, stl_dir)

    print("Exported STEP and STL files successfully:")
    for name, part in enclosure_parts.items():
        stl_mesh = trimesh.load_mesh(stl_dir / f"{name}.stl")
        ext = stl_mesh.extents
        print(
            f"  - {name}: vol={part.volume:.1f} mm^3, "
            f"print_bbox={ext[0]:.2f} x {ext[1]:.2f} x {ext[2]:.2f} mm, "
            f"watertight={stl_mesh.is_watertight}"
        )


if __name__ == "__main__":
    main()
