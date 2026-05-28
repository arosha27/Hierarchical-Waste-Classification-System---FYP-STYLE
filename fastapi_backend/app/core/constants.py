"""
constants.py — All domain-level constants for the 3-stage waste taxonomy.

These are extracted directly from the Streamlit app to guarantee the
FastAPI backend uses an identical label hierarchy as the training pipeline.
"""

# ── Stage 3 → Stage 2 mapping (36 fine-grained → 9 mid-level categories) ────
STAGE_3_TO_STAGE_2: dict[str, str] = {
    "A_Foods":                     "A_Green Waste",
    "B_Animal Dead Body":          "A_Green Waste",
    "C_Cardboard":                 "B_Recyclable Waste",
    "D_Newspaper":                 "B_Recyclable Waste",
    "E_Paper Cups":                "B_Recyclable Waste",
    "F_Papers":                    "B_Recyclable Waste",
    "G_Brown Glass":               "C_Glass",
    "H_Porcelin":                  "C_Glass",
    "I_Green Glass":               "C_Glass",
    "J_White Glass":               "C_Glass",
    "K_Beverage Cans":             "D_Metal",
    "L_Construction Scrap":        "D_Metal",
    "M_Metal Containers":          "D_Metal",
    "N_Plastic Bag":               "E_Polymer (Petrolium Based)",
    "O_Plastic Bottle":            "E_Polymer (Petrolium Based)",
    "Q_Plastic Containers":        "E_Polymer (Petrolium Based)",
    "R_Plastic Cups":              "E_Polymer (Petrolium Based)",
    "S_Tetra Pak":                 "E_Polymer (Petrolium Based)",
    "T_Clothes":                   "F_Leather and Fabric",
    "U_Shoes":                     "F_Leather and Fabric",
    "V_Gloves":                    "F_Leather and Fabric",
    "W_Masks":                     "G_Medical Waste",
    "Z_G_Battery":                 "G_Medical Waste",
    "Z_H_Thermometer":             "G_Medical Waste",
    "X_Bandai":                    "H_E Waste",
    "Z_B_Electrical Cables":       "H_E Waste",
    "Z_C_Electronic Chips":        "H_E Waste",
    "Z_D_Laptops":                 "H_E Waste",
    "Z_E_Small Appliances":        "H_E Waste",
    "Z_F_Smartphones":             "H_E Waste",
    "Y_Medicine and Medicine Strip": "I_Hazardous Waste",
    "Z_A_A_Syringe":               "I_Hazardous Waste",
    "Z_A_Diaper":                  "I_Hazardous Waste",
    "Z_I_Cigarette Butt":          "I_Hazardous Waste",
    "Z_J_Pesticidebottle":         "I_Hazardous Waste",
    "Z_K_Spray cans":              "I_Hazardous Waste",
}

# ── Stage 2 → Stage 1 mapping (9 mid-level → 2 broad categories) ─────────────
STAGE_2_TO_STAGE_1: dict[str, str] = {
    "A_Green Waste":               "A-Biodegradable",
    "B_Recyclable Waste":          "B-Non Biodegradable",
    "C_Glass":                     "B-Non Biodegradable",
    "D_Metal":                     "B-Non Biodegradable",
    "E_Polymer (Petrolium Based)": "B-Non Biodegradable",
    "F_Leather and Fabric":        "B-Non Biodegradable",
    "G_Medical Waste":             "B-Non Biodegradable",
    "H_E Waste":                   "B-Non Biodegradable",
    "I_Hazardous Waste":           "B-Non Biodegradable",
}

# ── Disposal guidance per Stage-2 category ───────────────────────────────────
DISPOSAL_GUIDE: dict[str, str] = {
    "A_Green Waste":               "Compost or send to organic waste collection. Can be used for biogas generation.",
    "B_Recyclable Waste":          "Flatten cardboard, bundle papers. Drop at recycling centre or kerbside pickup.",
    "C_Glass":                     "Rinse and sort by colour. Never mix with general waste — glass is 100% recyclable.",
    "D_Metal":                     "Clean and compact. Scrap yards accept most metals. Avoid landfill at all costs.",
    "E_Polymer (Petrolium Based)": "Check resin code (#1-#7). Rigid plastics go to recycling; soft film to plastic bag drop-off.",
    "F_Leather and Fabric":        "Donate wearable items. Non-wearable textiles go to textile banks — not regular bins.",
    "G_Medical Waste":             "Seal in a leak-proof container. Return to pharmacy or authorised medical waste collector.",
    "H_E Waste":                   "Take to certified e-waste facility. Never put in regular trash — contains toxic heavy metals.",
    "I_Hazardous Waste":           "Store in original container. Take to hazardous waste drop-off event. NEVER pour down drain.",
}

# ── Environmental impact notes per Stage-2 category ─────────────────────────
ENV_IMPACT: dict[str, str] = {
    "A_Green Waste":               "Composting diverts organic waste from landfill, reducing methane emissions.",
    "B_Recyclable Waste":          "Recycling paper saves trees and cuts CO₂ vs. virgin paper production.",
    "C_Glass":                     "Recycled glass melts at lower temps, saving energy in manufacturing.",
    "D_Metal":                     "Recycling aluminium uses 95% less energy than primary production.",
    "E_Polymer (Petrolium Based)": "Recycling plastic bottles saves energy and reduces ocean plastic pollution.",
    "F_Leather and Fabric":        "Textile recycling saves water and reduces fast-fashion landfill pressure.",
    "G_Medical Waste":             "Proper disposal prevents pathogen spread and groundwater contamination.",
    "H_E Waste":                   "Recovering rare metals from e-waste reduces toxic mining operations.",
    "I_Hazardous Waste":           "Safe disposal prevents soil/water contamination and protects ecosystems.",
}

# ── Valid inference modes ─────────────────────────────────────────────────────
INFERENCE_MODES: list[str] = ["cnn", "tta", "elm"]
