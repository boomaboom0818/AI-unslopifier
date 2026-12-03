"""Held-out 32-paragraph evaluation corpus and 20 watermark prompts for Phase 1."""

from __future__ import annotations

EVAL_PARAGRAPHS: list[dict[str, str]] = [
    # --- 8 Academic Abstracts (with numbers, citations, quotes, negations, epistemics) ---
    {
        "id": "acad_01_nlp",
        "domain": "academic_abstract",
        "text": (
            "Modern automated systems can detect subtle statistical patterns in generated language (Kirchenbauer, 2023). "
            "However, these detectors frequently misclassify formal essays written by non-native speakers because "
            "predictable phrasing resembles machine output. Although recent benchmarks suggest modest progress, "
            "no single classifier has proved reliable across all writing genres."
        ),
    },
    {
        "id": "acad_02_clinical",
        "domain": "academic_abstract",
        "text": (
            "The randomized clinical trial did not prove that the new treatment reduced mortality by 15 percent (Patel et al., 2024). "
            "Nevertheless, researchers observed a noticeable decline in hospital readmissions among elderly patients "
            "during the six-month follow-up period. In addition, participants reported fewer minor side effects "
            "in order to maintain daily comfort."
        ),
    },
    {
        "id": "acad_03_climate",
        "domain": "academic_abstract",
        "text": (
            "Satellite measurements collected between 2010 and 2024 indicate rapid glacial retreat across northern Greenland (Chen, 2025). "
            "Because warmer ocean currents accelerate basal melting, coastal ice shelves lose structural stability "
            "faster than earlier models predicted. Furthermore, the researchers caution that these findings do not "
            "imply uniform sea-level rise along every coastline."
        ),
    },
    {
        "id": "acad_04_economics",
        "domain": "academic_abstract",
        "text": (
            "Empirical studies of urban housing markets demonstrate that strict zoning rules often restrict new construction (Glaeser, 2021). "
            "Consequently, rent prices climb steadily in metropolitan regions with strong job growth. "
            "Although municipal subsidies can assist low-income households, economists argue that "
            "\"supply-side bottlenecks\" remain the central barrier to long-term affordability."
        ),
    },
    {
        "id": "acad_05_neuro",
        "domain": "academic_abstract",
        "text": (
            "Functional imaging experiments reveal that brief daytime naps improve memory consolidation in healthy adults (Walker, 2022). "
            "During slow-wave sleep, hippocampal circuits replay recent sensory experiences to strengthen cortical connections. "
            "However, the authors never claimed that short naps can replace a full eight-hour night of rest."
        ),
    },
    {
        "id": "acad_06_materials",
        "domain": "academic_abstract",
        "text": (
            "Solid-state lithium batteries promise higher energy density and safer thermal behavior than conventional liquid cells (Kim et al., 2024). "
            "Prior to commercial deployment, engineers must overcome brittle ceramic interfaces that degrade after 500 charging cycles. "
            "Moreover, manufacturing costs remain high due to the fact that thin electrolyte layers require cleanroom processing."
        ),
    },
    {
        "id": "acad_07_security",
        "domain": "academic_abstract",
        "text": (
            "Cryptographic audit logs allow distributed organizations to verify whether sensitive records were altered without authorization (Rivest, 2020). "
            "In spite of strong theoretical guarantees, practical deployments occasionally suffer from poor key management. "
            "Therefore, security teams carry out regular penetration tests to uncover hidden configuration flaws."
        ),
    },
    {
        "id": "acad_08_education",
        "domain": "academic_abstract",
        "text": (
            "Longitudinal classroom surveys across 42 public schools suggest that formative feedback boosts student persistence (Hattie, 2023). "
            "When teachers provide timely written comments, learners revise weak arguments with greater confidence. "
            "Nevertheless, standardized exams alone cannot capture creative problem-solving skills."
        ),
    },
    # --- 8 Technical / Engineering Prose ---
    {
        "id": "tech_01_distributed",
        "domain": "technical",
        "text": (
            "Distributed consensus protocols coordinate replicated state machines across unreliable computer networks. "
            "Although leader election recovers cleanly from isolated node crashes, sudden network partitions can stall write requests. "
            "Consequently, systems engineers monitor heartbeat latency carefully to prevent cascading timeouts."
        ),
    },
    {
        "id": "tech_02_databases",
        "domain": "technical",
        "text": (
            "Modern analytical databases store tabular records in compressed columnar files to accelerate large aggregation queries. "
            "Because disk bandwidth is often the primary bottleneck, skipping irrelevant columns saves substantial time. "
            "In addition, vectorized execution engines process batches of values efficiently inside CPU caches."
        ),
    },
    {
        "id": "tech_03_compilers",
        "domain": "technical",
        "text": (
            "Optimizing compilers analyze control-flow graphs to eliminate redundant instructions before emitting machine code. "
            "While aggressive inlining can remove function call overhead, excessive code expansion may hurt instruction cache performance. "
            "Therefore, compiler heuristics balance execution speed against binary size."
        ),
    },
    {
        "id": "tech_04_robotics",
        "domain": "technical",
        "text": (
            "Autonomous warehouse robots rely on optical depth sensors and wheel encoders to navigate crowded aisles safely. "
            "When unexpected obstacles block a planned route, onboard planners compute smooth detours within 50 milliseconds. "
            "Moreover, fleet managers update digital floor maps continuously as pallet racks move."
        ),
    },
    {
        "id": "tech_05_networking",
        "domain": "technical",
        "text": (
            "Congestion control algorithms adjust transmission rates dynamically to avoid overwhelming intermediate network routers. "
            "If packet loss spikes unexpectedly, the sender reduces its window size to restore stable throughput. "
            "However, wireless links frequently drop packets due to radio interference rather than genuine congestion."
        ),
    },
    {
        "id": "tech_06_crypto",
        "domain": "technical",
        "text": (
            "Zero-knowledge proofs enable one party to confirm a mathematical statement without revealing the underlying secret witness. "
            "In recent years, succinct proof systems have shrunk verification times to a few milliseconds on ordinary laptops. "
            "Nevertheless, generating complex proofs still demands considerable memory and compute."
        ),
    },
    {
        "id": "tech_07_grid",
        "domain": "technical",
        "text": (
            "Utility-scale solar installations supply clean electricity during sunny afternoons, yet clouds can trigger abrupt output drops. "
            "In order to keep grid frequency steady, operators dispatch fast-responding battery banks and flexible hydroelectric turbines. "
            "Furthermore, accurate weather forecasts help utilities schedule reserves hours ahead."
        ),
    },
    {
        "id": "tech_08_bioeng",
        "domain": "technical",
        "text": (
            "Microfluidic chips guide tiny droplets of biological fluid through etched glass channels for rapid diagnostic testing. "
            "Because each assay consumes minimal reagent volume, clinics can screen dozens of samples simultaneously at low cost. "
            "Still, preventing microscopic air bubbles inside narrow channels requires careful surface coatings."
        ),
    },
    # --- 8 Humanities / Social Science Essays ---
    {
        "id": "hum_01_history",
        "domain": "humanities",
        "text": (
            "During the late nineteenth century, rapid railway expansion transformed rural commerce across western Europe. "
            "Local farmers could suddenly transport perishable goods to distant urban markets within a single day. "
            "Consequently, regional price gaps narrowed and small market towns grew into busy commercial hubs."
        ),
    },
    {
        "id": "hum_02_philosophy",
        "domain": "humanities",
        "text": (
            "Moral philosophers have long debated whether ethical duties depend strictly on outcomes or on universal principles. "
            "Although utilitarian frameworks offer clear guidance for public policy, critics warn that they can overlook individual rights. "
            "Therefore, contemporary theorists often blend both perspectives when evaluating difficult dilemmas."
        ),
    },
    {
        "id": "hum_03_literature",
        "domain": "humanities",
        "text": (
            "Victorian novelists frequently used serialized magazine chapters to build suspense among middle-class readers. "
            "Because authors received immediate letters from subscribers, plot lines occasionally shifted midstream to address public reactions. "
            "In addition, vivid domestic details anchored sprawling narratives in familiar everyday settings."
        ),
    },
    {
        "id": "hum_04_sociology",
        "domain": "humanities",
        "text": (
            "Public libraries serve as vital civic spaces where residents from diverse backgrounds gather without financial barriers. "
            "Beyond lending printed books, modern branches host literacy workshops, job-search clinics, and quiet study rooms. "
            "However, shrinking municipal budgets have forced many neighborhoods to shorten evening opening hours."
        ),
    },
    {
        "id": "hum_05_law",
        "domain": "humanities",
        "text": (
            "Appellate courts review written trial transcripts rather than hearing fresh witness testimony in person. "
            "When statutory wording appears ambiguous, judges examine legislative history and prior precedents to reach a consistent ruling. "
            "Nevertheless, dissenting opinions often highlight unresolved tensions in constitutional interpretation."
        ),
    },
    {
        "id": "hum_06_arthistory",
        "domain": "humanities",
        "text": (
            "Renaissance painters mastered linear perspective to create convincing illusions of architectural depth on flat wooden panels. "
            "Patrons commissioned grand altarpieces not only to decorate chapels but also to display civic prestige. "
            "Moreover, guild workshops trained young apprentices in pigment grinding long before they touched a finished canvas."
        ),
    },
    {
        "id": "hum_07_linguistics",
        "domain": "humanities",
        "text": (
            "Spoken dialects evolve continuously as speakers borrow fresh expressions from neighboring communities and popular media. "
            "Although self-appointed grammarians often lament informal slang, historical linguists view language change as entirely natural. "
            "For example, many respected English idioms began as playful street metaphors centuries ago."
        ),
    },
    {
        "id": "hum_08_policy",
        "domain": "humanities",
        "text": (
            "International trade agreements lower tariff barriers so exporters can reach foreign customers more easily. "
            "At the same time, rapid industrial shifts can disrupt manufacturing towns that rely on a single employer. "
            "Therefore, policymakers increasingly pair open trade with retraining grants for displaced workers."
        ),
    },
    # --- 8 General Writing ---
    {
        "id": "gen_01_weather",
        "domain": "general",
        "text": (
            "The weather today was cold and overcast, making the long walk across campus feel unusually quiet. "
            "Several students hurried toward the library to finish their assignments before the evening lecture began. "
            "Inside the reading room, warm lamps and soft footsteps created a calm atmosphere."
        ),
    },
    {
        "id": "gen_02_remote",
        "domain": "general",
        "text": (
            "Remote work has reshaped how small teams collaborate on complex software projects. "
            "Although informal hallway conversations are harder to replicate online, clear written documentation "
            "helps everyone stay aligned across different time zones. Moreover, flexible schedules reduce daily commuting stress."
        ),
    },
    {
        "id": "gen_03_transit",
        "domain": "general",
        "text": (
            "Expanding dedicated bus lanes along busy avenues can dramatically shorten morning commutes for thousands of riders. "
            "When buses no longer sit trapped behind parked delivery vans, arrival times become far more predictable. "
            "Consequently, drivers feel more comfortable leaving their personal cars at home."
        ),
    },
    {
        "id": "gen_04_cooking",
        "domain": "general",
        "text": (
            "Roasting seasonal vegetables at high heat caramelizes their natural sugars and creates crisp golden edges. "
            "A light drizzle of olive oil and a pinch of flaky salt are usually enough to bring out bright flavors. "
            "In addition, leftover roasted carrots and squash blend smoothly into hearty winter soups."
        ),
    },
    {
        "id": "gen_05_conservation",
        "domain": "general",
        "text": (
            "Restoring coastal wetlands protects shoreline communities from severe storm surges while sheltering migratory birds. "
            "In spite of decades of urban drainage, volunteer groups have replanted native marsh grasses along several estuaries. "
            "Within a few seasons, juvenile fish and wading herons returned to the revitalized channels."
        ),
    },
    {
        "id": "gen_06_music",
        "domain": "general",
        "text": (
            "Learning an acoustic instrument trains patience because steady daily practice matters far more than occasional marathons. "
            "Beginners often struggle with awkward finger positions during their initial weeks, yet muscle memory develops surprisingly quickly. "
            "Eventually, playing familiar melodies becomes a relaxing evening ritual."
        ),
    },
    {
        "id": "gen_07_architecture",
        "domain": "general",
        "text": (
            "Well-designed apartment courtyards invite natural daylight into interior rooms while shielding residents from street noise. "
            "Shaded benches and native shrubs turn modest shared spaces into welcoming spots for neighbors to chat. "
            "Similarly, wide balconies encourage people to spend mild spring afternoons outdoors."
        ),
    },
    {
        "id": "gen_08_journalism",
        "domain": "general",
        "text": (
            "Local investigative reporters spend months reviewing public contracts and interviewing neighborhood residents before publishing a story. "
            "Because thorough fact-checking takes time, small newsrooms must choose their priorities carefully. "
            "Nevertheless, accurate community reporting remains essential for holding municipal agencies accountable."
        ),
    },
]

WATERMARK_PROMPTS: list[str] = [
    "In recent years, researchers studying urban transportation have found that",
    "Modern software teams working across different regions often rely on",
    "During the nineteenth century, new printing technologies changed how",
    "Environmental scientists monitoring coastal ecosystems have observed that",
    "When students prepare for demanding university examinations, effective study habits",
    "Advances in medical imaging now allow clinicians to examine subtle",
    "Public libraries continue to play an essential role in local communities because",
    "Engineers designing next-generation battery packs must carefully balance",
    "Historians examining early trade networks across the Mediterranean note that",
    "Small independent restaurants face rising supply costs, yet many owners",
    "Recent experiments in cognitive psychology demonstrate that brief periods of rest",
    "Automated quality inspection systems in modern factories can identify tiny",
    "City planners hoping to reduce summer heat islands increasingly plant",
    "Although remote education expands access for rural learners, instructors",
    "Economists analyzing regional labor markets have noticed a steady shift toward",
    "Musicians recording acoustic albums in small studios often prefer simple",
    "Marine biologists tracking migratory whales along the Pacific coast report that",
    "Clear technical documentation helps new developers understand complex codebases",
    "Agricultural researchers testing drought-resistant grain varieties have discovered that",
    "Community gardens in dense residential neighborhoods provide fresh produce and",
]
