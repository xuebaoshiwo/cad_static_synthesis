from topoop.protocol import OpEmission


OP_META = {
    "op_id": "l1_w2_thin_slotted_sheet_plate",
    "layer": "L1",
    "consumes_l0": "profile_1",
    "prefix": "shplt",
    "description": "Thin profile-derived sheet-metal mounting plate with paired radiused lightening slots and a broad central mounting land.",
}


def emit(rng, l0_items=None) -> OpEmission:
    prof = l0_items[0]
    width, height = prof.bbox_2d
    max_span = max(width, height)
    min_span = min(width, height)

    sheet_t = round(max_span * rng.uniform(0.060, 0.095), 2)
    slot_length = round(min_span * rng.uniform(0.20, 0.27), 2)
    slot_width = round(min_span * rng.uniform(0.065, 0.095), 2)
    spacing_factor = round(rng.uniform(1.65, 1.85), 2)

    linear_params = {
        "sheet_t": sheet_t,
        "slot_length": slot_length,
        "slot_width": slot_width,
    }

    aux_params = {
        "spacing_factor": spacing_factor,
        "slot_angle": 90 if width >= height else 0,
    }

    derived_exprs = [
        ("slot_pitch", "spacing_factor * slot_length"),
    ]

    if width >= height:
        derived_exprs.append(
            ("slot_centers", "[(-slot_pitch / 2, 0), (slot_pitch / 2, 0)]")
        )
    else:
        derived_exprs.append(
            ("slot_centers", "[(0, -slot_pitch / 2), (0, slot_pitch / 2)]")
        )

    stmts = [
        f'result = cq.Workplane("XY"){prof.wire_expr}.extrude(sheet_t)',
        'result = result.faces(">Z").workplane().pushPoints(slot_centers).slot2D(slot_length, slot_width, slot_angle).cutThruAll()',
    ]

    return OpEmission(
        op_id=OP_META["op_id"],
        layer=OP_META["layer"],
        prefix=OP_META["prefix"],
        linear_params=linear_params,
        aux_params=aux_params,
        derived_exprs=derived_exprs,
        stmts=stmts,
        sym_hints={"depth": "sheet_t"},
        uses_math=False,
    )
