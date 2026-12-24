from math import hypot

from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_b05_swept_manifold_body",
    "layer": "L1",
    "consumes_l0": "profile_and_path",
    "prefix": "swpb",
    "description": "Curved swept manifold body with an integral circular base mounting flange.",
}


def emit(rng, l0_items=None) -> OpEmission:
    prof, path = l0_items
    width, height = prof.bbox_2d
    section_r = 0.5 * hypot(width, height)

    flange_r = round(section_r * rng.uniform(1.18, 1.32), 2)
    flange_t = round(section_r * rng.uniform(0.24, 0.38), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={
            "flange_r": flange_r,
            "flange_t": flange_t,
        },
        aux_params={},
        derived_exprs=[],
        stmts=[
            f'result = cq.Workplane("{path.start_plane}"){prof.wire_expr}.sweep({path.path_var})',
            'flange = cq.Workplane("XY").circle(flange_r).extrude(-flange_t)',
            "result = result.union(flange)",
        ],
        uses_math=False,
    )
