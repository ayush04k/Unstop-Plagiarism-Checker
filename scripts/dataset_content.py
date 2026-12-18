"""Synthetic text content for the sample dataset.

Everything here is original, synthetic text written for this project (no real student data,
no copyrighted material). The "AI-generated" sample was written by an LLM (Claude) on request,
in a typical chatbot register, so that the AI detector has a genuine LLM sample to test on.

Structure:
  CASE_PROMPT   - the shared ~150-word case header every case-competition answer repeats
                  (Scenario 4: benign common boilerplate).
  ANSWERS       - original analytical answers; each is a list of paragraphs.
  KB_ARTICLES   - the local "web" reference knowledge base used for external similarity.
"""

CASE_PROMPT = (
    "CASE COMPETITION 2026 - ROUND 1: MERIDIAN CYCLES\n"
    "Case brief: Meridian Cycles is a mid-sized manufacturer of urban commuter bicycles with annual "
    "revenue of 240 million dollars, selling through 600 independent retailers and a growing online "
    "channel. In the third quarter, operating margins contracted by 4.2 percent because of rising "
    "component costs, port delays, and a sudden shortage of aluminium frames from its main overseas "
    "supplier. Management must decide how to restore profitability without damaging its reputation "
    "for reliable delivery.\n"
    "Question instructions: Submissions must not exceed three pages. Diagnose the root causes of the "
    "margin decline, recommend one primary strategic response and two supporting actions, estimate the "
    "expected financial impact, and identify the main risks of your plan. All claims should be supported "
    "with reasoning, and any external sources must be cited in a references list at the end of the "
    "document. Teams are judged on analytical depth, feasibility, and clarity of communication."
)

# The paragraph that is (a) copied verbatim into case_alpha_copy.pdf and (b) read aloud in
# pitch_crossmodal.mp4. Kept in one place so the ground truth is exact.
ALPHA_CORE = (
    "The core competitive advantage should rely on vertical integration of the frame supply chain. "
    "By acquiring a minority stake in a regional frame fabricator and eventually moving frame welding "
    "in-house, Meridian can convert its most volatile input cost into a controllable internal cost. "
    "We estimate that this move would recover roughly two percentage points of margin within eighteen "
    "months, while also shortening lead times to under four weeks for the most popular models."
)

# Text read aloud in the original (non-plagiarised) video pitch.
PITCH_ORIGINAL_SPEECH = (
    "Hello judges, we are Team Lantern. Our idea is a shared tool library for apartment buildings. "
    "Residents borrow drills, ladders and pressure washers from a locked cabinet in the basement "
    "instead of buying equipment they use twice a year. We charge a small monthly fee to the "
    "building, and every tool is tracked with a simple tag so nothing goes missing."
)

# Page-structured answers. Each answer is a list of "pages"; each page is a list of paragraphs.
# Explicit page boundaries give us exact page numbers as ground truth.
ANSWERS = {
    "alpha": [
        [
            "The margin contraction at Meridian Cycles is not a single event but the result of three "
            "compounding pressures. Aluminium frame prices rose faster than the company could adjust its "
            "retail price list, port congestion lengthened lead times from six weeks to eleven, and "
            "expedited air freight was used to protect delivery promises. Together these factors consumed "
            "most of the gross margin buffer that the company had built over the previous two years.",
        ],
        [
            ALPHA_CORE,
            "Two supporting actions reinforce the primary move. First, Meridian should renegotiate "
            "volume commitments with its two largest component vendors in exchange for longer contracts "
            "and faster payment. Second, it should introduce a modest seasonal surcharge on premium models "
            "so that future cost spikes are shared with retailers instead of absorbed entirely.",
            "The main risk is capital intensity. Frame welding requires specialised equipment and trained "
            "staff, and an acquisition could distract management during a fragile quarter. We would "
            "therefore stage the investment, with a go or no-go review after the first twelve months.",
        ],
    ],
    "beta": [
        [
            "Our analysis starts from the observation that Meridian's problem is as much about revenue "
            "design as about cost. The company agrees a single annual price list with its 600 retailers, "
            "which means that any inflation arriving mid-year is swallowed by Meridian alone. A pricing "
            "structure that cannot move is effectively a free option handed to the market.",
        ],
        [
            "We recommend replacing the fixed annual list with a quarterly price corridor linked to a "
            "published index of aluminium and freight costs. Retailers would see a transparent formula, "
            "and Meridian would regain the ability to pass through genuine cost increases. Early "
            "conversations with retailers are essential, because trust is the real currency in this "
            "channel.",
            "As supporting actions we suggest bundling accessories such as lights and locks with higher "
            "margin models, and trimming promotional rebates that currently reward volume rather than "
            "profitability. We expect the corridor and the rebate changes together to recover about "
            "three points of margin over a year.",
            "The key danger is retailer backlash. A few large dealers might switch to competing brands "
            "if they feel the new formula is a disguised price rise. A pilot with fifty friendly "
            "retailers would reveal the real reaction before a full roll-out.",
        ],
    ],
    "gamma": [
        [
            "Meridian's difficulty is concentration. One overseas supplier provides most frames, and "
            "when that supplier stumbled the entire production plan stumbled with it. Cost inflation "
            "and port delays only magnified a weakness that was already built into the sourcing map.",
        ],
        [
            "Our primary recommendation is to move roughly forty percent of frame purchasing to a "
            "supplier within a day's truck journey of the main assembly plant. Nearshoring costs more "
            "per frame, yet it removes ocean freight, customs delays and most currency exposure. The "
            "higher unit price is offset by lower safety stock and far fewer emergency shipments.",
            "Supporting actions include a joint forecasting process with both suppliers and a small "
            "reserve of semi-finished frames kept at the plant for the five best-selling models. "
            "Taken together these steps should raise margin by about two and a half points once the "
            "new supplier reaches full volume.",
            "We see two risks. A nearby supplier may lack the capacity to scale quickly, and local "
            "labour costs could rise. Qualification audits and a staged volume ramp mitigate both.",
        ],
    ],
    "delta": [
        [
            "Looking at Meridian through an operations lens, the quarter's losses came from poor "
            "visibility. Managers learned about the frame shortage only when assembly lines were "
            "already idle, and by then the only remaining option was expensive air freight.",
        ],
        [
            "Supply chain resilience refers to the ability of a network of suppliers, manufacturers and "
            "distributors to anticipate disruptions, absorb their impact and recover quickly. Resilient "
            "networks typically combine supplier diversification, strategic inventory buffers, and "
            "real-time visibility into shipments, which allows managers to reroute orders before delays "
            "reach customers.",
            "Applying this idea, we propose an inventory analytics dashboard that tracks supplier lead "
            "times, vessel positions and stock cover for each component, with automatic alerts when "
            "cover drops below three weeks. The tool costs little compared with a single air freight "
            "emergency and should avoid most of them.",
            "The risk is data quality, because suppliers may share information late or inconsistently. "
            "We would write minimum reporting standards into future contracts.",
        ],
    ],
    "epsilon": [
        [
            "A closer look at the sales mix shows that Meridian sells forty-one distinct bicycle models, "
            "yet five of them generate nearly sixty percent of profit. The long tail of slow models "
            "requires its own frame sizes, paint colours and spare parts, multiplying purchasing "
            "complexity exactly when suppliers are least able to deliver.",
        ],
        [
            "We therefore recommend rationalising the range from forty-one models to about twenty-five. "
            "Fewer variants mean larger orders per part, simpler forecasting and less working capital "
            "tied up in slow stock. Models that are cut would be offered as limited clearance editions "
            "to avoid damaging retailer relationships.",
            "Two supporting actions follow. Meridian should standardise frame geometry across "
            "neighbouring models so that one fabricated frame can serve several products, and it should "
            "move to build-to-order for rare colours. We calculate a margin gain of around two points.",
            "The risk is losing niche customers who loyally buy specialist models. A survey of "
            "retailers would show which low volume models carry strategic value despite weak profit.",
        ],
    ],
    "zeta": [
        [
            "The third quarter exposed how dependent Meridian is on independent retailers for every "
            "sale. When product was late, retailers lost customers and Meridian lost the relationship. "
            "Meanwhile the online channel, though small, earns a markedly higher margin per bicycle.",
        ],
        [
            "Our primary recommendation is to grow direct-to-consumer sales from eight percent to "
            "twenty percent of revenue within two years. Customers would order online and collect "
            "from a partner retailer, who earns a smaller assembly fee instead of a full dealer margin. "
            "This protects local shops while capturing more value for Meridian.",
            "We add two supporting steps: a loyalty scheme that rewards online customers with free "
            "annual servicing, and a pre-order programme that gives production planners earlier and "
            "firmer demand signals. We project an improvement of about three margin points.",
            "The main risk is channel conflict. Retailers may view the plan as competition, so the "
            "partner collection model and transparent communication are critical.",
        ],
    ],
    # Genuine LLM-written sample (written by Claude on request; chatbot register on purpose).
    "ai_generated": [
        [
            "In today's rapidly evolving business landscape, Meridian Cycles faces a multifaceted "
            "challenge that requires a comprehensive and holistic strategic response. It is important to "
            "note that the contraction in operating margins is driven by several interconnected factors, "
            "including rising component costs, port delays, and supplier shortages. Furthermore, "
            "addressing these issues effectively will require a balanced approach that leverages both "
            "short-term tactical measures and long-term strategic investments.",
        ],
        [
            "To begin with, Meridian should prioritize diversifying its supplier base. By cultivating "
            "relationships with multiple suppliers across different geographic regions, the company can "
            "mitigate risk, enhance resilience, and ensure continuity of supply. Additionally, "
            "implementing robust inventory management practices will help optimize working capital and "
            "reduce the likelihood of stockouts. Moreover, investing in digital tools can provide "
            "valuable insights, enabling data-driven decision-making across the organization.",
            "It is also worth emphasizing that effective communication with stakeholders is essential. "
            "By maintaining transparency with retailers and customers, Meridian can preserve its "
            "reputation for reliability while navigating these challenges. In conclusion, a "
            "multi-pronged strategy that combines supplier diversification, operational excellence, and "
            "stakeholder engagement will position Meridian for sustainable long-term success. However, "
            "it is crucial to continuously monitor risks and remain agile in an ever-changing "
            "environment.",
        ],
    ],
}

# Non-case documents (no shared header). Urban agriculture pair = paraphrase scenario.
URBAN_SOURCE = [
    [
        "Urban agriculture is often dismissed as a hobby for city dwellers with spare time, yet the "
        "evidence suggests it can meaningfully improve food security in dense neighbourhoods. Rooftop "
        "gardens, community plots and vertical farms shorten the distance between the grower and the "
        "consumer, which reduces spoilage and transport emissions. Fresh vegetables also become cheaper "
        "and easier to obtain in districts that supermarkets have historically ignored.",
        "A second argument concerns resilience. Cities that rely entirely on long supply routes are "
        "exposed whenever a storm, strike or fuel shortage interrupts deliveries. A network of small "
        "local producers cannot replace commercial agriculture, but it provides a buffer that keeps "
        "basic produce available during the first difficult days of a crisis.",
    ],
    [
        "Critics point out that land in city centres is expensive and that yields per square metre are "
        "modest compared with rural farms. This objection is fair, and it explains why urban agriculture "
        "works best when it uses space that would otherwise sit empty, such as flat roofs, unused lots "
        "and the walls of tall buildings. Under those conditions the opportunity cost is low and the "
        "social benefits, including education and neighbourhood cohesion, are an added bonus.",
    ],
]

URBAN_REWORDED = [
    [
        "Many people treat city farming as a pastime for those with free weekends, but research "
        "indicates it can genuinely strengthen access to nutritious food in crowded districts. Growing "
        "produce on roofs, in shared allotments or in stacked indoor farms brings growers physically "
        "closer to buyers, cutting both waste during storage and emissions from trucking. Residents of "
        "areas long overlooked by large grocery chains also gain cheaper, more convenient fresh greens.",
        "Robustness is another reason to support it. When a city depends wholly on distant suppliers, "
        "any hurricane, walkout or fuel crunch that halts shipments leaves it vulnerable. Although a web "
        "of modest neighbourhood growers could never substitute for industrial farming, it acts as a "
        "cushion that keeps essential vegetables on shelves through the opening days of an emergency.",
    ],
    [
        "Sceptics note that real estate downtown is costly and that output per square metre trails that "
        "of countryside farms. That criticism has merit, which is why city growing is most sensible when "
        "it occupies spaces otherwise left idle, for instance level rooftops, vacant plots and building "
        "facades. In such cases the cost of lost alternative use is small, and wider benefits such as "
        "learning opportunities and stronger community ties come as a bonus.",
    ],
]

# Local "web" knowledge base (synthetic, original text). Stands in for web search results.
KB_ARTICLES = {
    "supply_chain_resilience": (
        "Supply Chain Resilience (synthetic reference article)\n\n"
        "Supply chain resilience refers to the ability of a network of suppliers, manufacturers and "
        "distributors to anticipate disruptions, absorb their impact and recover quickly. Resilient "
        "networks typically combine supplier diversification, strategic inventory buffers, and "
        "real-time visibility into shipments, which allows managers to reroute orders before delays "
        "reach customers.\n\n"
        "Disruptions come in many forms, including natural disasters, labour disputes, port congestion "
        "and sudden changes in trade policy. Companies that map their suppliers beyond the first tier "
        "usually discover hidden concentrations of risk that were invisible in routine reporting."
    ),
    "inventory_management_basics": (
        "Inventory Management Basics (synthetic reference article)\n\n"
        "Inventory management balances two opposing costs. Holding too much stock ties up cash and "
        "increases storage expenses, while holding too little risks stockouts and lost sales. Common "
        "tools include safety stock calculations, reorder points, and periodic review policies that "
        "adjust order quantities to observed demand.\n\n"
        "Modern systems add demand forecasting and automated alerts, but the underlying trade-off "
        "remains the same: service level against working capital."
    ),
    "community_gardens_overview": (
        "Community Gardens Overview (synthetic reference article)\n\n"
        "A community garden is a shared piece of land where residents grow vegetables, herbs and "
        "flowers. Gardens are usually run by volunteer committees and funded through small membership "
        "fees or municipal grants. Beyond food, they are valued for providing green space, promoting "
        "physical activity, and encouraging contact between neighbours."
    ),
}


# ---------------------------------------------------------------------------------------------
# Wikipedia-based submissions (real-world external sources; Wikipedia text is CC BY-SA 4.0).
# The verbatim / spoken passages are read from reference_kb/wikipedia/*.txt by build_dataset.py so
# the ground truth is exact. Only the student's own commentary and the paraphrase are written here.
# ---------------------------------------------------------------------------------------------
WIKI_COPY_INTRO = (
    "Strategy notes: what vertical integration means. Before recommending anything to a bicycle "
    "manufacturer it helps to be precise about the term, so the definition is set out first."
)
WIKI_COPY_COMMENTARY = [
    "In the Meridian setting the useful question is how far up the chain to go. Owning a frame "
    "fabricator outright is a bold form of backward integration, whereas a long partnership with a "
    "fabricator gives some of the control for far less capital. I would test the idea on a single "
    "frame family first and measure scrap rates and delivery times before committing more money.",
    "Whatever route is chosen, the board should write down in advance what result would make it "
    "reverse course. Integration decisions are hard to undo, and the evidence needed to justify "
    "them should be agreed before the money is spent, not afterwards.",
]

# Original paraphrase (written for this project) of the opening of the Wikipedia article "Lean manufacturing".
WIKI_PARAPHRASE = (
    "Lean production is a way of running a business around three ideas: make only what is required "
    "at the moment it is required, fix problems the instant they appear, and let employees themselves "
    "improve how the work is done. The central aim is to cut out every activity that adds nothing "
    "for the customer. Just-in-time methods deal narrowly with when stock arrives so that carrying "
    "costs fall, whereas lean thinking goes further and shortens the time products spend moving "
    "through the whole organisation, from marketing to customer support. Taking in materials only "
    "when they are needed lowers storage expense and waste and lifts output and earnings."
)
WIKI_PARAPHRASE_COMMENTARY = [
    "For Meridian the practical lesson is that stock held against uncertain supply is a cost, not a "
    "safeguard. Yet an approach that removes every buffer is dangerous when a single supplier can "
    "fail, so we would keep a small reserve of the five fastest-selling frame sizes while applying "
    "lean ideas to assembly and packing.",
]
