HEADS = {
    "organ_invasion": 2,
    "emvi": 2,
    "mesorectal_nodes": 2,
    "mrf": 2,
    "invasion_depth": 5,
    "invasion_layer": 6,
    "t_stage": 11,
    "n_stage": 8,
    "location": 3,
    "treatment": 2,
    "t2_signal": 4,
    "post_change": 4,
}
REGRESSION = ("anal_distance_mm", "tumor_length_mm")


def structure_heads(cfg):
    schema = cfg.get("structure_schema", "report14")
    if schema not in ("report14", "report13"):
        raise ValueError("Unknown structure schema: " + schema)
    return {
        k: n for (k, n) in HEADS.items() if schema != "report13" or k != "post_change"
    }


HEAD_CLASSES = {
    "organ_invasion": ["negative", "positive"],
    "emvi": ["score0-2", "score3-4"],
    "mesorectal_nodes": ["absent", "present"],
    "mrf": ["negative", "positive"],
    "invasion_depth": ["0", "(0,1]mm", "(1,5]mm", "(5,15]mm", ">15mm"],
    "invasion_layer": [
        "no_residual",
        "submucosa",
        "muscularis",
        "mesorectal_fat",
        "peritoneum",
        "adjacent_organ",
    ],
    "t_stage": [
        "T0",
        "T1",
        "T2",
        "T3a",
        "T3b",
        "T3c",
        "T3d",
        "T3_unspecified",
        "T4a",
        "T4b",
        "T4_unspecified",
    ],
    "n_stage": [
        "N0",
        "N1a",
        "N1b",
        "N1c",
        "N1_unspecified",
        "N2a",
        "N2b",
        "N2_unspecified",
    ],
    "location": ["lower", "middle", "upper"],
    "treatment": ["before", "after"],
    "t2_signal": ["low", "isointense", "high", "mixed"],
    "post_change": ["minor_regression", "major_regression", "stable", "progression"],
}
