import math

from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l2_f11_shell_cavity_wall",
    "layer": "L2",
    "requires_port": "body_shell",
    "prefix": "shlw",
    "description": "Hollow the host solid into an open cavity housing with uniform inward wall thickness.",
}


def emit(rng, port) -> OpEmission:
    face_sel = rng.choice(port.shell_faces)

    min_wall = math.ceil(max(0.8, 0.045 * port.min_dim) * 100) / 100
    max_wall = math.floor(0.115 * port.min_dim * 100) / 100

    if min_wall > max_wall:
        raise ValueError("Host minimum dimension is too small for the required wall thickness.")

    wall_t = round(rng.uniform(min_wall, max_wall), 2)

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params={"wall_t": wall_t},
        aux_params={},
        derived_exprs=[],
        stmts=[
            f"result = result.faces('{face_sel}').shell(-wall_t)",
        ],
        uses_math=False,
    )
