from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_w2_3axis_cnc_port_block",
    "layer": "L2",
    "requires_port": "body_cross_axis",
    "prefix": "cncbx",
    "description": "Orthogonal stepped and beveled mounting pads with recessed cross-bores, counterbored fasteners, and vertical flange drilling.",
}


def emit(rng, port) -> OpEmission:
    linear_params = {
        "front_width": round(port.dx * rng.uniform(0.54, 0.64), 2),
        "side_width": round(port.dy * rng.uniform(0.54, 0.64), 2),
        "pad_height": round(port.dz * rng.uniform(0.58, 0.70), 2),
        "projection": round(port.min_dim * rng.uniform(0.24, 0.31), 2),
    }

    aux_params = {
        "step_ratio": round(rng.uniform(0.60, 0.66), 2),
        "cap_ratio": round(rng.uniform(0.81, 0.87), 2),
        "bevel_ratio": round(rng.uniform(0.075, 0.105), 2),
        "bore_ratio": round(rng.uniform(0.18, 0.22), 2),
        "pocket_ratio": round(rng.uniform(0.13, 0.18), 2),
    }

    derived_exprs = [
        ("gauge", "min(front_width, side_width, pad_height)"),
        ("shoulder", "projection * step_ratio"),
        ("cap_depth", "projection - shoulder"),
        ("cap_height", "pad_height * cap_ratio"),
        ("corner_bevel", "gauge * bevel_ratio"),
        ("lip_bevel", "min(0.22 * cap_depth, 0.035 * gauge)"),
        ("front_cap_width", "front_width * cap_ratio"),
        ("side_cap_width", "side_width * cap_ratio"),
        ("front_bore_d", "gauge * bore_ratio"),
        ("side_bore_d", "0.78 * front_bore_d"),
        ("pocket_length", "0.42 * gauge"),
        ("pocket_width", "0.30 * gauge"),
        ("pocket_depth", "projection * pocket_ratio"),
        ("fastener_d", "0.085 * gauge"),
        ("head_d", "0.155 * gauge"),
        ("head_depth", "0.42 * cap_depth"),
        ("fastener_depth", "0.86 * projection"),
        ("front_pitch", "0.59 * front_width"),
        ("side_pitch", "0.59 * side_width"),
        ("vertical_d", "0.105 * gauge"),
        ("drill_station", "0.48 * shoulder"),
        ("drill_reach", "0.65 * pad_height"),
    ]

    stmts = [
        "stock_bounds = result.val().BoundingBox()",
        "stock_center = stock_bounds.center",
        "front_reach = 0.5 * stock_bounds.ylen + shoulder",
        "side_reach = 0.5 * stock_bounds.xlen + shoulder",
        'front_pad = cq.Workplane("XZ", origin=stock_center.toTuple()).rect(front_width, pad_height).extrude(front_reach).edges("|Y").chamfer(corner_bevel)',
        'front_pad = front_pad.faces("<Y").workplane(centerOption="CenterOfBoundBox").rect(front_cap_width, cap_height).extrude(cap_depth)',
        'front_pad = front_pad.faces("<Y").edges().chamfer(lip_bevel)',
        'side_pad = cq.Workplane("YZ", origin=stock_center.toTuple()).rect(side_width, pad_height).extrude(side_reach).edges("|X").chamfer(corner_bevel)',
        'side_pad = side_pad.faces(">X").workplane(centerOption="CenterOfBoundBox").rect(side_cap_width, cap_height).extrude(cap_depth)',
        'side_pad = side_pad.faces(">X").edges().chamfer(lip_bevel)',
        "result = result.union(front_pad)",
        "result = result.union(side_pad)",
        'result = result.faces("<Y").workplane(centerOption="CenterOfBoundBox").slot2D(pocket_length, pocket_width, angle=90).cutBlind(-pocket_depth)',
        'result = result.faces("<Y").workplane(centerOption="CenterOfBoundBox").hole(front_bore_d)',
        'result = result.faces("<Y").workplane(centerOption="CenterOfBoundBox").pushPoints([(-front_pitch / 2, 0), (front_pitch / 2, 0)]).cboreHole(fastener_d, head_d, head_depth, depth=fastener_depth)',
        'result = result.faces(">X").workplane(centerOption="CenterOfBoundBox").slot2D(pocket_length, pocket_width, angle=90).cutBlind(-pocket_depth)',
        'result = result.faces(">X").workplane(centerOption="CenterOfBoundBox").hole(side_bore_d)',
        'result = result.faces(">X").workplane(centerOption="CenterOfBoundBox").pushPoints([(-side_pitch / 2, 0), (side_pitch / 2, 0)]).cboreHole(fastener_d, head_d, head_depth, depth=fastener_depth)',
        "front_station = -0.5 * stock_bounds.ylen - drill_station",
        "side_station = 0.5 * stock_bounds.xlen + drill_station",
        "flange_drills = [(-0.18 * front_width, front_station), (0.18 * front_width, front_station), (side_station, -0.18 * side_width), (side_station, 0.18 * side_width)]",
        'vertical_tools = cq.Workplane("XY", origin=stock_center.toTuple()).pushPoints(flange_drills).circle(vertical_d / 2).extrude(drill_reach, both=True)',
        "result = result.cut(vertical_tools)",
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=stmts,
        uses_math=False,
    )
