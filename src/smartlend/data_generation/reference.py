"""Reference data and simulation assumptions.

EVERY VALUE HERE IS A SIMULATION ASSUMPTION
"""
TENURES = [12, 24, 36, 48, 60]

# state: (region, sampling weight, cities)   weights are normalised in code
STATES = {
    "Tamil Nadu": ("South", 0.22, ["Chennai", "Coimbatore", "Madurai", "Salem", "Tiruchirappalli", "Tirunelveli"]),
    "Karnataka": ("South", 0.10, ["Bengaluru", "Mysuru", "Hubballi", "Mangaluru"]),
    "Andhra Pradesh": ("South", 0.08, ["Vijayawada", "Visakhapatnam", "Guntur", "Tirupati"]),
    "Telangana": ("South", 0.08, ["Hyderabad", "Warangal", "Karimnagar"]),
    "Kerala": ("South", 0.05, ["Kochi", "Thiruvananthapuram", "Kozhikode"]),
    "Maharashtra": ("West", 0.11, ["Mumbai", "Pune", "Nagpur", "Nashik"]),
    "Gujarat": ("West", 0.06, ["Ahmedabad", "Surat", "Rajkot"]),
    "Rajasthan": ("North", 0.05, ["Jaipur", "Jodhpur", "Udaipur"]),
    "Uttar Pradesh": ("North", 0.06, ["Lucknow", "Kanpur", "Varanasi", "Agra"]),
    "Punjab": ("North", 0.03, ["Ludhiana", "Amritsar"]),
    "West Bengal": ("East", 0.04, ["Kolkata", "Siliguri", "Durgapur"]),
    "Odisha": ("East", 0.02, ["Bhubaneswar", "Cuttack"]),
    "Madhya Pradesh": ("Central", 0.04, ["Indore", "Bhopal", "Jabalpur"]),
}

# Arbitrary regional risk offsets (logit scale). Proxy-variable / fairness discussion: Phase 12.
STATE_RISK = {
    "Tamil Nadu": -0.10, "Karnataka": -0.05, "Andhra Pradesh": 0.00, "Telangana": -0.02,
    "Kerala": -0.05, "Maharashtra": 0.05, "Gujarat": -0.05, "Rajasthan": 0.10,
    "Uttar Pradesh": 0.15, "Punjab": 0.05, "West Bengal": 0.10, "Odisha": 0.12,
    "Madhya Pradesh": 0.08,
}

EMPLOYMENT = {
    "salaried": dict(share=0.28, income_median=45000,
                     vehicles={"passenger_car": 0.55, "suv_muv": 0.40, "three_wheeler": 0.05}),
    "self_employed_business": dict(share=0.25, income_median=70000,
                                   vehicles={"light_commercial": 0.25, "passenger_car": 0.20, "suv_muv": 0.20,
                                             "construction_equipment": 0.20, "heavy_commercial": 0.15}),
    "self_employed_professional": dict(share=0.07, income_median=90000,
                                       vehicles={"passenger_car": 0.45, "suv_muv": 0.55}),
    "transport_operator": dict(share=0.28, income_median=55000,
                               vehicles={"light_commercial": 0.35, "heavy_commercial": 0.35,
                                         "bus": 0.10, "three_wheeler": 0.20}),
    "agriculturist": dict(share=0.12, income_median=35000,
                          vehicles={"tractor": 0.80, "light_commercial": 0.20}),
}
EMPLOYMENT_RISK = {"salaried": -0.25, "self_employed_professional": -0.15, "self_employed_business": 0.10,
                   "transport_operator": 0.15, "agriculturist": 0.20}
EMPLOYMENT_BUREAU_ADJ = {"salaried": 15, "agriculturist": -15}

BUSINESS_CATEGORIES = {
    "self_employed_business": ["retail trade", "manufacturing", "construction contractor", "agri-trading", "services"],
    "self_employed_professional": ["medical practice", "accounting", "architecture", "consulting"],
    "transport_operator": ["goods transport", "passenger transport", "logistics fleet"],
    "agriculturist": ["farming", "dairy", "horticulture"],
}

VEHICLE_SPEC = {
    "passenger_car": dict(median=800_000, sigma=0.35, base_rate=9.5, new_share=0.70, risk=-0.10,
                          tenure_p=[0.05, 0.15, 0.35, 0.30, 0.15],
                          makers=["Maruti Suzuki", "Hyundai", "Tata Motors", "Honda", "Toyota"]),
    "suv_muv": dict(median=1_500_000, sigma=0.35, base_rate=10.0, new_share=0.70, risk=-0.05,
                    tenure_p=[0.05, 0.15, 0.30, 0.30, 0.20],
                    makers=["Mahindra", "Toyota", "Hyundai", "Tata Motors", "Kia"]),
    "light_commercial": dict(median=900_000, sigma=0.30, base_rate=12.0, new_share=0.60, risk=0.10,
                             tenure_p=[0.05, 0.20, 0.40, 0.25, 0.10],
                             makers=["Tata Motors", "Ashok Leyland", "Mahindra", "Maruti Suzuki"]),
    "heavy_commercial": dict(median=2_800_000, sigma=0.30, base_rate=12.5, new_share=0.50, risk=0.20,
                             tenure_p=[0.03, 0.12, 0.30, 0.35, 0.20],
                             makers=["Tata Motors", "Ashok Leyland", "BharatBenz", "Eicher"]),
    "bus": dict(median=3_000_000, sigma=0.30, base_rate=12.5, new_share=0.55, risk=0.15,
                tenure_p=[0.03, 0.12, 0.30, 0.35, 0.20],
                makers=["Tata Motors", "Ashok Leyland", "Eicher"]),
    "tractor": dict(median=700_000, sigma=0.30, base_rate=13.0, new_share=0.80, risk=0.15,
                    tenure_p=[0.05, 0.20, 0.35, 0.30, 0.10],
                    makers=["Mahindra", "Sonalika", "TAFE", "John Deere", "Escorts"]),
    "construction_equipment": dict(median=3_500_000, sigma=0.35, base_rate=13.5, new_share=0.50, risk=0.25,
                                   tenure_p=[0.03, 0.15, 0.35, 0.32, 0.15],
                                   makers=["JCB", "Caterpillar", "Tata Hitachi", "Volvo CE"]),
    "three_wheeler": dict(median=300_000, sigma=0.25, base_rate=16.0, new_share=0.90, risk=0.30,
                          tenure_p=[0.15, 0.35, 0.35, 0.12, 0.03],
                          makers=["Bajaj", "Piaggio", "Mahindra", "TVS"]),
}