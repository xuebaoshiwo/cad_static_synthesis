from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b03_stepped_dual_extrude",
    "layer": "L1",
    "consumes_l0": "profile_1",
    "prefix": "stpd",
    "description": "Two-tier stepped flange with a profiled base and a centered cylindrical collar or rectangular tower.",
}


def emit(rng, l0_items=None) -> OpEmission:
    prof = l0_items[0]
    span = max(prof.bbox_2d)
    minor_span = min(prof.bbox_2d)

    linear_params = {
        "base_h": round(rng.uniform(0.22, 0.36) * span, 2),
        "collar_h": round(rng.uniform(0.38, 0.68) * span, 2),
    }

    if rng.choice((True, False)):
        linear_params["collar_r"] = round(
            rng.uniform(0.26, 0.34) * minor_span, 2
        )
        collar_wire = ".circle(collar_r)"
    else:
        linear_params["collar_w"] = round(
            rng.uniform(0.30, 0.38) * minor_span, 2
        )
        linear_params["collar_d"] = round(
            rng.uniform(0.26, 0.36) * minor_span, 2
        )
        collar_wire = ".rect(collar_w, collar_d)"

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params={},
        derived_exprs=[],
        stmts=[
            f'result = cq.Workplane("XY"){prof.wire_expr}.extrude(base_h)',
            f'result = result.faces(">Z").workplane(){collar_wire}.extrude(collar_h)',
        ],
        sym_hints={"height": "base_h + collar_h"},
        uses_math=False,
    )
