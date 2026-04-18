"""
data_loader.py
==============
Loads the insurance-policy-docs dataset from HuggingFace.
Falls back to rich synthetic data if the dataset is unavailable.
"""

import logging
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Synthetic insurance data (mirrors bdr-ai-org/insurance-policy-docs-dataset)
# ---------------------------------------------------------------------------

SYNTHETIC_DOCUMENTS = [
    {
        "doc_id": "POL-001",
        "title": "HealthShield Comprehensive Medical Policy",
        "content": {
            "full_text": (
                "HealthShield Comprehensive Medical Policy – Policy Number: HSM-2024-001. "
                "This policy provides comprehensive medical coverage for the insured and eligible dependents. "
                "Coverage includes hospitalization, outpatient consultations, surgical procedures, diagnostic tests, "
                "prescription medications, and emergency services worldwide. "
                "The annual premium is ₹18,500 for an individual and ₹45,000 for a family floater plan. "
                "The sum insured ranges from ₹3,00,000 to ₹50,00,000 depending on the plan variant chosen. "
                "Pre-existing diseases are covered after a 36-month waiting period from the policy inception date. "
                "Critical illnesses such as cancer, heart attack, kidney failure, and stroke are covered from day one "
                "under the Critical Illness Rider when added to the base policy. "
                "Cashless treatment is available at more than 7,000 network hospitals across India. "
                "Reimbursement claims must be submitted within 30 days of discharge. "
                "The policy is renewable annually and cannot be cancelled by the insurer as long as premiums are paid on time. "
                "Room rent sub-limit is 1% of sum insured per day for general ward and 2% for ICU. "
                "No-claim bonus of 10% is added to the sum insured for each claim-free year, up to 50%. "
                "Maternity benefits are available after a 24-month waiting period with a sub-limit of ₹50,000 per delivery. "
                "AYUSH treatments (Ayurveda, Yoga, Unani, Siddha, Homoeopathy) are covered up to ₹20,000 per year."
            ),
            "sections": [
                {
                    "section_id": "S1",
                    "title": "Coverage & Benefits",
                    "text": (
                        "Coverage includes hospitalization for more than 24 hours, day-care procedures, "
                        "pre- and post-hospitalization expenses (60 days before, 90 days after), "
                        "ambulance charges up to ₹5,000 per hospitalization, and organ donor expenses. "
                        "Mental health treatments are now covered on par with physical illnesses as per IRDAI guidelines."
                    ),
                },
                {
                    "section_id": "S2",
                    "title": "Exclusions",
                    "text": (
                        "The policy does not cover cosmetic or aesthetic treatments, self-inflicted injuries, "
                        "injuries due to participation in adventure sports or war, "
                        "treatment for alcoholism or drug abuse, dental treatments (unless due to an accident), "
                        "vision correction procedures such as LASIK, and experimental therapies not approved by medical authorities."
                    ),
                },
                {
                    "section_id": "S3",
                    "title": "Claim Procedure",
                    "text": (
                        "For cashless claims, inform the insurer's TPA at least 48 hours before planned hospitalization "
                        "or within 24 hours of emergency admission. "
                        "For reimbursement, submit all original bills, discharge summary, investigation reports, "
                        "doctor prescriptions, and the duly signed claim form within 30 days of discharge. "
                        "Claims are settled within 30 working days from receipt of all documents."
                    ),
                },
                {
                    "section_id": "S4",
                    "title": "Premium & Renewal",
                    "text": (
                        "Premiums are based on age, sum insured, and plan type. "
                        "A grace period of 30 days is provided for premium payment after the due date. "
                        "Policies lapsed for non-payment can be revived within 90 days by paying arrears plus interest. "
                        "Lifetime renewability is guaranteed irrespective of claims made."
                    ),
                },
            ],
        },
        "qa_pairs": [
            {
                "question": "What is the waiting period for pre-existing diseases?",
                "answer": "Pre-existing diseases are covered after a 36-month waiting period from the policy inception date.",
            },
            {
                "question": "How many network hospitals offer cashless treatment?",
                "answer": "Cashless treatment is available at more than 7,000 network hospitals across India.",
            },
            {
                "question": "What is the no-claim bonus offered by this policy?",
                "answer": "A no-claim bonus of 10% is added to the sum insured for each claim-free year, up to a maximum of 50%.",
            },
            {
                "question": "What is the room rent sub-limit for ICU?",
                "answer": "The room rent sub-limit for ICU is 2% of the sum insured per day.",
            },
            {
                "question": "Within how many days must reimbursement claims be submitted?",
                "answer": "Reimbursement claims must be submitted within 30 days of discharge.",
            },
        ],
    },
    {
        "doc_id": "POL-002",
        "title": "AutoSafe Motor Vehicle Insurance Policy",
        "content": {
            "full_text": (
                "AutoSafe Motor Vehicle Insurance – Policy Number: AVM-2024-002. "
                "This comprehensive motor insurance policy covers private cars, two-wheelers, and commercial vehicles. "
                "Own damage coverage protects against loss or damage to the insured vehicle due to accident, fire, theft, "
                "natural calamities (flood, earthquake, cyclone), and riots. "
                "Third-party liability coverage is mandatory under the Motor Vehicles Act 1988 and covers bodily injury, "
                "death, or property damage caused to a third party. "
                "The Insured Declared Value (IDV) is the maximum claim amount for total loss or theft and is calculated "
                "based on the manufacturer's listed selling price minus depreciation. "
                "IDV reduces by 5% in the first 6 months, 15% in the first year, 20% in the second year, "
                "30% in the third year, 40% in the fourth year, and 50% in the fifth year. "
                "Zero depreciation add-on eliminates depreciation deductions on replaced parts during claims. "
                "Return to Invoice (RTI) add-on covers the gap between IDV and original invoice price in case of total loss. "
                "Engine protection add-on covers hydrostatic lock and consequential engine damage due to water ingression. "
                "Roadside assistance add-on provides 24/7 towing, flat tyre, fuel delivery, and locksmith services. "
                "No-claim bonus ranges from 20% (1 claim-free year) to 50% (5+ consecutive claim-free years). "
                "Compulsory deductible is ₹1,000 for private cars up to 1500cc and ₹2,000 for cars above 1500cc."
            ),
            "sections": [
                {
                    "section_id": "S1",
                    "title": "Own Damage Coverage",
                    "text": (
                        "Own damage covers accidental damage, fire and explosion, self-ignition, lightning, "
                        "burglary, housebreaking or theft, riot and strike, malicious act, "
                        "terrorist activity, earthquake, flood, cyclone, and transit by rail, road, air, or water. "
                        "Partial loss claims are subject to depreciation on parts unless the zero depreciation add-on is active."
                    ),
                },
                {
                    "section_id": "S2",
                    "title": "Third-Party Liability",
                    "text": (
                        "Third-party bodily injury or death liability is unlimited as per the Motor Vehicles Act. "
                        "Third-party property damage is covered up to ₹7.5 lakh. "
                        "Personal accident cover of ₹15 lakh is mandatory for the owner-driver."
                    ),
                },
                {
                    "section_id": "S3",
                    "title": "Exclusions",
                    "text": (
                        "Claims are excluded if the vehicle is driven by an unlicensed driver, "
                        "under the influence of alcohol or drugs, outside geographical limits (except Nepal and Bangladesh), "
                        "or used for purposes beyond the policy scope (e.g., racing). "
                        "Wear and tear, mechanical or electrical breakdown, and consequential loss are also excluded."
                    ),
                },
                {
                    "section_id": "S4",
                    "title": "Claim Process",
                    "text": (
                        "Report the claim within 24 hours of the incident. "
                        "Do not move the vehicle without intimating the insurer except for safety reasons. "
                        "Survey will be conducted within 24 hours of notification for major claims. "
                        "Garage network repairs settle claims directly; personal garage repairs require advance approval."
                    ),
                },
            ],
        },
        "qa_pairs": [
            {
                "question": "What is the no-claim bonus after 5 consecutive claim-free years?",
                "answer": "The no-claim bonus after 5 or more consecutive claim-free years is 50%.",
            },
            {
                "question": "What does the zero depreciation add-on cover?",
                "answer": "The zero depreciation add-on eliminates depreciation deductions on replaced parts during motor insurance claims.",
            },
            {
                "question": "What is the compulsory deductible for private cars above 1500cc?",
                "answer": "The compulsory deductible for private cars above 1500cc is ₹2,000.",
            },
            {
                "question": "What does the Return to Invoice add-on cover?",
                "answer": "The Return to Invoice add-on covers the gap between the IDV and the original invoice price in case of total loss or theft.",
            },
            {
                "question": "What is the third-party property damage limit?",
                "answer": "Third-party property damage is covered up to ₹7.5 lakh.",
            },
        ],
    },
    {
        "doc_id": "POL-003",
        "title": "HomeGuard Property Insurance Policy",
        "content": {
            "full_text": (
                "HomeGuard Property Insurance – Policy Number: HGP-2024-003. "
                "This policy provides comprehensive protection for residential properties including structure and contents. "
                "Structure coverage protects the physical building including walls, roof, floors, and fixed fittings "
                "against fire, lightning, explosion, implosion, aircraft damage, riots, strikes, "
                "malicious damage, storm, cyclone, typhoon, tempest, hurricane, tornado, flood, inundation, "
                "landslide, rockslide, bursting of water tanks, pipes, earthquake, and impact damage. "
                "Contents coverage protects household goods, electronics, furniture, jewelry (up to ₹2 lakh), "
                "and personal belongings against the same perils. "
                "Liability coverage protects homeowners against third-party claims arising on the insured premises. "
                "The policy sum insured for structure is based on the reinstatement value (cost of reconstruction), "
                "not market value. "
                "Earthquake cover is available as a standard inclusion in Zone III, IV, and V areas. "
                "Burglary and theft of contents are covered on a separate floater basis. "
                "Loss of rent (up to 12 months) is covered if the property becomes uninhabitable due to an insured peril. "
                "The policy is on an agreed value basis for jewelry and artwork with prior valuation certificate. "
                "Annual premium starts at ₹2,500 for a ₹25 lakh property."
            ),
            "sections": [
                {
                    "section_id": "S1",
                    "title": "Structure Coverage",
                    "text": (
                        "Structure coverage applies to the main building, compound walls, gates, "
                        "underground water tanks, water/electricity supply lines, and swimming pools. "
                        "Reinstatement value basis ensures the full cost of rebuilding to original specification is covered "
                        "without deduction for depreciation, provided the property is rebuilt."
                    ),
                },
                {
                    "section_id": "S2",
                    "title": "Contents Coverage",
                    "text": (
                        "Contents are insured on an indemnity basis (market value at time of loss). "
                        "Portable electronics (laptops, cameras) are covered under an All-Risk extension. "
                        "Jewelry and valuables above ₹2 lakh require a separate valuation certificate. "
                        "Domestic appliances are covered up to ₹1 lakh without individual itemization."
                    ),
                },
                {
                    "section_id": "S3",
                    "title": "Exclusions",
                    "text": (
                        "Excluded perils include war, nuclear risk, willful destruction, electrical/mechanical breakdown, "
                        "gradual deterioration, vermin, and normal wear and tear. "
                        "Properties under construction or unoccupied for more than 30 consecutive days require special endorsement. "
                        "Loss of cash, credit cards, and deeds/manuscripts are excluded."
                    ),
                },
                {
                    "section_id": "S4",
                    "title": "Claims",
                    "text": (
                        "Report claim within 15 days of the incident. "
                        "For burglary claims, a First Information Report (FIR) from police is mandatory. "
                        "Surveyor is appointed within 72 hours of claim intimation. "
                        "Final settlement is within 30 days of submission of all documents."
                    ),
                },
            ],
        },
        "qa_pairs": [
            {
                "question": "What is the basis of sum insured for home structure?",
                "answer": "The sum insured for structure is based on the reinstatement value, i.e., the cost of reconstruction, not the market value.",
            },
            {
                "question": "Is earthquake covered in HomeGuard policy?",
                "answer": "Yes, earthquake cover is available as a standard inclusion in Zone III, IV, and V seismic areas.",
            },
            {
                "question": "What is required for burglary claims under HomeGuard?",
                "answer": "For burglary claims, a First Information Report (FIR) from the police is mandatory.",
            },
            {
                "question": "How long is loss of rent covered?",
                "answer": "Loss of rent is covered for up to 12 months if the property becomes uninhabitable due to an insured peril.",
            },
        ],
    },
    {
        "doc_id": "POL-004",
        "title": "LifeSecure Term Insurance Policy",
        "content": {
            "full_text": (
                "LifeSecure Term Insurance – Policy Number: LST-2024-004. "
                "LifeSecure is a pure term life insurance plan providing high life coverage at low premiums. "
                "The policy pays the sum assured to the nominee upon death of the life insured during the policy term. "
                "Coverage is available for policy terms of 10, 15, 20, 25, or 30 years. "
                "The minimum sum assured is ₹25 lakh and the maximum is ₹10 crore subject to underwriting. "
                "Entry age is 18 to 65 years and the maximum maturity age is 75 years. "
                "Premium payment modes available: single pay, limited pay (5/10/12/15 years), or regular pay (equal to policy term). "
                "The policy includes an inbuilt terminal illness benefit that accelerates 50% of the sum assured "
                "upon diagnosis of a terminal illness with life expectancy of 6 months or less. "
                "Optional riders include Accidental Death Benefit (additional sum assured on accidental death), "
                "Critical Illness Rider (lump sum on diagnosis of 36 listed critical illnesses), "
                "Waiver of Premium on Disability, and Waiver of Premium on Critical Illness. "
                "Income replacement option pays 1% of sum assured per month for 10 years instead of lump sum. "
                "Return of Premium variant refunds all premiums paid if the insured survives the policy term. "
                "Death benefit is paid within 30 days of receipt of all claim documents."
            ),
            "sections": [
                {
                    "section_id": "S1",
                    "title": "Death Benefit",
                    "text": (
                        "On death of the life insured, the nominee receives the sum assured. "
                        "Death can be due to any cause including natural, accidental, or illness-related. "
                        "Suicide is excluded in the first year of the policy or within one year of revival. "
                        "The benefit is paid as a lump sum or in monthly income form as per the option chosen at inception."
                    ),
                },
                {
                    "section_id": "S2",
                    "title": "Riders & Add-ons",
                    "text": (
                        "Critical Illness Rider covers 36 conditions including cancer, heart attack, stroke, "
                        "kidney failure, major organ transplant, multiple sclerosis, and paralysis. "
                        "Accidental Death Benefit pays an additional 100% of the base sum assured. "
                        "Waiver of Premium rider waives future premiums if the insured becomes totally and permanently disabled."
                    ),
                },
                {
                    "section_id": "S3",
                    "title": "Premium & Tax",
                    "text": (
                        "Premiums qualify for tax deduction under Section 80C up to ₹1.5 lakh per year. "
                        "Death benefit is exempt from income tax under Section 10(10D). "
                        "Critical illness benefit is exempt under Section 10(10D) as it is part of the life insurance policy. "
                        "GST at 18% is applicable on the premium paid."
                    ),
                },
                {
                    "section_id": "S4",
                    "title": "Exclusions",
                    "text": (
                        "Suicide within 12 months of policy issue or revival is excluded; "
                        "premiums paid are refunded to the nominee. "
                        "Death due to pre-existing undisclosed conditions discovered within 3 years may lead to claim repudiation. "
                        "Fraudulent disclosure or misrepresentation voids the policy."
                    ),
                },
            ],
        },
        "qa_pairs": [
            {
                "question": "What is the maximum sum assured under LifeSecure term plan?",
                "answer": "The maximum sum assured is ₹10 crore, subject to underwriting.",
            },
            {
                "question": "How many critical illnesses are covered under the Critical Illness Rider?",
                "answer": "The Critical Illness Rider covers 36 listed critical illnesses.",
            },
            {
                "question": "Is suicide covered under the LifeSecure term policy?",
                "answer": "Suicide within 12 months of policy issue or revival is excluded, but premiums paid are refunded to the nominee.",
            },
            {
                "question": "What is the terminal illness benefit under LifeSecure?",
                "answer": "The inbuilt terminal illness benefit accelerates 50% of the sum assured on diagnosis of a terminal illness with life expectancy of 6 months or less.",
            },
        ],
    },
    {
        "doc_id": "POL-005",
        "title": "TravelSafe International Travel Insurance",
        "content": {
            "full_text": (
                "TravelSafe International Travel Insurance – Policy Number: TSI-2024-005. "
                "This policy covers individuals and families travelling abroad for leisure, business, or study purposes. "
                "Medical emergency coverage up to USD 5,00,000 includes hospitalisation, emergency surgery, "
                "evacuation to the nearest adequate medical facility, and repatriation of mortal remains. "
                "Trip cancellation coverage reimburses non-refundable expenses (flights, hotels, tours) "
                "if the trip is cancelled due to medical emergency, death of insured or immediate family, "
                "natural disaster at destination, or visa denial. "
                "Trip delay coverage pays USD 100 per day (max USD 500) if departure is delayed beyond 6 hours. "
                "Baggage loss coverage pays up to USD 3,000 for permanently lost checked baggage. "
                "Baggage delay coverage pays USD 200 for essential purchases if baggage is delayed more than 12 hours. "
                "Passport loss coverage reimburses cost of obtaining an emergency passport up to USD 500. "
                "Personal liability coverage up to USD 2,00,000 for accidental damage to third-party property or injury abroad. "
                "Adventure sports coverage (skiing, scuba diving, bungee jumping) is available as an optional add-on. "
                "Pre-existing conditions are covered for emergency stabilisation only. "
                "The policy is valid for single trips up to 180 days or annual multi-trip plans with each trip limited to 30, 45, or 60 days."
            ),
            "sections": [
                {
                    "section_id": "S1",
                    "title": "Medical Coverage",
                    "text": (
                        "Emergency medical expenses include inpatient and outpatient treatment, "
                        "dental emergencies (up to USD 500), emergency evacuation, and compassionate visit "
                        "(economy class return ticket for one family member if insured is hospitalised for more than 5 days). "
                        "24/7 assistance helpline co-ordinates all medical services abroad."
                    ),
                },
                {
                    "section_id": "S2",
                    "title": "Trip Cancellation & Interruption",
                    "text": (
                        "Trip cancellation covers up to 100% of non-refundable prepaid travel expenses. "
                        "Trip interruption covers additional costs to return home early due to covered reasons. "
                        "Financial insolvency of the airline or travel operator is also a covered reason for cancellation."
                    ),
                },
                {
                    "section_id": "S3",
                    "title": "Exclusions",
                    "text": (
                        "Pre-existing conditions beyond emergency stabilisation, travel to destinations under government advisory, "
                        "self-inflicted injuries, alcohol or drug-influenced incidents, "
                        "pregnancy beyond 28 weeks, and participation in professional sports are excluded. "
                        "COVID-19 hospitalisation is covered; quarantine costs are not."
                    ),
                },
                {
                    "section_id": "S4",
                    "title": "Claims",
                    "text": (
                        "Contact the 24/7 emergency helpline immediately for medical emergencies. "
                        "All claims must be intimated within 30 days of the event. "
                        "Submit original bills, medical reports, police reports (for theft), and airline documents (for delay) "
                        "within 60 days of return to India. Claims are settled in INR at the prevailing exchange rate."
                    ),
                },
            ],
        },
        "qa_pairs": [
            {
                "question": "What is the maximum medical emergency coverage under TravelSafe?",
                "answer": "Medical emergency coverage is up to USD 5,00,000.",
            },
            {
                "question": "What is the baggage delay compensation under TravelSafe?",
                "answer": "Baggage delay coverage pays USD 200 for essential purchases if baggage is delayed more than 12 hours.",
            },
            {
                "question": "Are pre-existing conditions covered under TravelSafe?",
                "answer": "Pre-existing conditions are covered for emergency stabilisation only.",
            },
            {
                "question": "Is COVID-19 covered under TravelSafe?",
                "answer": "Yes, COVID-19 hospitalisation is covered, but quarantine costs are not.",
            },
            {
                "question": "What is the trip delay compensation amount per day?",
                "answer": "Trip delay coverage pays USD 100 per day with a maximum of USD 500 if departure is delayed beyond 6 hours.",
            },
        ],
    },
]


def load_dataset_with_fallback():
    """
    Attempt to load HuggingFace dataset; fall back to synthetic data.
    Returns list of document dicts matching dataset schema.
    """
    try:
        from datasets import load_dataset
        logger.info("Attempting to load HuggingFace dataset …")
        ds = load_dataset("bdr-ai-org/insurance-policy-docs-dataset")
        split = list(ds.keys())[0]
        docs = [ds[split][i] for i in range(len(ds[split]))]
        if docs:
            logger.info(f"✅ Loaded {len(docs)} documents from HuggingFace dataset.")
            return docs
        raise ValueError("Dataset is empty")
    except Exception as e:
        logger.warning(f"⚠️  HuggingFace dataset unavailable ({e}). Using synthetic data.")
        logger.info(f"✅ Loaded {len(SYNTHETIC_DOCUMENTS)} synthetic insurance documents.")
        return SYNTHETIC_DOCUMENTS


def extract_texts_and_qa(docs):
    """
    Extract flat text, section texts, and QA pairs from document list.
    Returns (texts: list[str], qa_pairs: list[dict])
    """
    texts = []
    all_qa = []

    for doc in docs:
        # Build full text from content
        content = doc.get("content", {})
        full_text = content.get("full_text", "")
        sections = content.get("sections", [])

        parts = []
        if full_text:
            parts.append(full_text)
        for sec in sections:
            sec_text = sec.get("text", "")
            if sec_text:
                parts.append(f"[{sec.get('title', 'Section')}] {sec_text}")

        combined = " ".join(parts).strip()
        if combined:
            texts.append({"doc_id": doc.get("doc_id", ""), "title": doc.get("title", ""), "text": combined})

        # QA pairs
        for qa in doc.get("qa_pairs", []):
            qa["doc_id"] = doc.get("doc_id", "")
            all_qa.append(qa)

    logger.info(f"Extracted {len(texts)} documents and {len(all_qa)} QA pairs.")
    return texts, all_qa


if __name__ == "__main__":
    docs = load_dataset_with_fallback()
    texts, qa_pairs = extract_texts_and_qa(docs)
    print(f"\nDocuments  : {len(texts)}")
    print(f"QA Pairs   : {len(qa_pairs)}")
    print(f"\nSample doc title : {texts[0]['title']}")
    print(f"Sample QA        : {qa_pairs[0]['question']}")
