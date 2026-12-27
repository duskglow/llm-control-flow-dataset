# axis_scout Report

Generated: `2026-12-27T05:51:06.364760+00:00`

## Run Configuration

| Field | Value |
| --- | --- |
| Target Model | `Qwen/Qwen2.5-0.5B` |
| Target Layer | `12` |
| Decomposition Method | `sae` |
| Samples x Hidden Dim | `48000 x 896` |
| Local Labeling Model | `Qwen4-35B-A3B` (`<local-openai-endpoint>`) |
| Verification Threshold | `balanced_accuracy >= 0.75` |
| High-Coherence Filter | `coherence >= 2.00`, `kurtosis >= 3.00`, `unique_docs_top30 >= 5` |

## Pipeline Counts

| Category | Count |
| --- | ---: |
| Total Extracted Latents/Components | 3584 |
| Dropped Dead Latents | 0 |
| Dropped Saturated Latents | 0 |
| Structural Noise (`structural_noise.jsonl`) | 563 |
| Non-Structural Candidate Axes | 3021 |
| Labeled & Verified (`labeled_verified.jsonl`) | 341 |
| **Flagged High-Coherence Unnameable (`flagged_unnameable.jsonl`)** | **2680** |
| Low-Coherence Unverified / Unnameable | 0 |

## Token Usage by Stage

| Stage | Fresh API Calls | Cache Hits (last run) | Prompt Tokens | Completion Tokens | Total Tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| `label` | 3055 | 87 | 5,263,618 | 415,302 | 5,678,920 |
| `verify` | 387 | 3 | 506,292 | 41,648 | 547,940 |
| **Total (cumulative API log)** | **3442** | — | **5,769,910** | **456,950** | **6,226,860** |

## Top 15 Verified Axes

| Rank | Axis ID | Proposed Label | Category | Bal. Acc | F1 | Kappa | Kurtosis | Coherence |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `sae_01636` | Person surname tokens in biographical text | `semantic` | 1.000 | 1.000 | 1.000 | 35.13 | 6.07 |
| 2 | `sae_00129` | Person surname tokens, often in name lists | `semantic` | 1.000 | 1.000 | 1.000 | 25.10 | 5.63 |
| 3 | `sae_02153` | Parenthetical abbreviation or pronunciation glosses | `surface_syntax` | 1.000 | 1.000 | 1.000 | 24.33 | 5.63 |
| 4 | `sae_01817` | Subword fragments of personal surnames | `surface_syntax` | 1.000 | 1.000 | 1.000 | 29.04 | 5.58 |
| 5 | `sae_02755` | Code identifiers inside source-code snippets | `surface_syntax` | 1.000 | 1.000 | 1.000 | 34.48 | 5.56 |
| 6 | `sae_03466` | Place-name (toponym) tokens, often mid-word fragments | `semantic` | 1.000 | 1.000 | 1.000 | 23.00 | 5.54 |
| 7 | `sae_01317` | Code and arithmetic expression tokens | `surface_syntax` | 1.000 | 1.000 | 1.000 | 38.50 | 5.52 |
| 8 | `sae_02951` | Subword fragments of person names | `surface_syntax` | 1.000 | 1.000 | 1.000 | 25.72 | 5.51 |
| 9 | `sae_02808` | Programming source-code token / identifier context | `surface_syntax` | 1.000 | 1.000 | 1.000 | 40.32 | 5.49 |
| 10 | `sae_02927` | Source-code context versus natural-language prose | `semantic` | 1.000 | 1.000 | 1.000 | 32.56 | 5.49 |
| 11 | `sae_00101` | Word-internal subword fragments of rare tokens | `surface_syntax` | 1.000 | 1.000 | 1.000 | 26.18 | 5.43 |
| 12 | `sae_02411` | Proper-name tokens, especially personal names | `semantic` | 1.000 | 1.000 | 1.000 | 23.25 | 5.43 |
| 13 | `sae_00111` | Bibliographic metadata, citations, and timestamps | `pragmatic` | 1.000 | 1.000 | 1.000 | 25.19 | 5.40 |
| 14 | `sae_01016` | Interior subword fragment, word continues after token | `surface_syntax` | 1.000 | 1.000 | 1.000 | 19.39 | 5.40 |
| 15 | `sae_00447` | Geographic place names / location entities | `semantic` | 1.000 | 1.000 | 1.000 | 24.59 | 5.40 |

## Top 15 Flagged High-Coherence Unnameable Axes

Axes that passed structural-noise filtering and show strong cross-document activation coherence, yet the local LLM either answered `UNNAMEABLE` or failed blind Half B verification.

| Rank | Axis ID | Reason | Attempted Label | Half B Bal. Acc | Coherence | Kurtosis | Top/Med | Unique Docs (Top-30) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `sae_03173` | `failed_half_b_verification` | Person surname tokens in biographical open... | 0.500 | 5.77 | 27.43 | 10.01 | 30 |
| 2 | `sae_00961` | `failed_half_b_verification` | Temporal and discourse adverbial markers | 0.667 | 5.45 | 20.27 | 8.29 | 30 |
| 3 | `sae_01147` | `failed_half_b_verification` | Subword tokens containing punctuation (hyp... | 0.417 | 5.43 | 19.86 | 8.47 | 30 |
| 4 | `sae_03217` | `llm_unnameable` | UNNAMEABLE | — | 5.38 | 20.21 | 8.33 | 30 |
| 5 | `sae_00693` | `llm_unnameable` | UNNAMEABLE | — | 5.36 | 21.77 | 8.77 | 28 |
| 6 | `sae_00955` | `failed_half_b_verification` | Concrete physical nouns (objects, substanc... | 0.583 | 5.35 | 18.91 | 8.02 | 30 |
| 7 | `sae_01486` | `llm_unnameable` | UNNAMEABLE | — | 5.34 | 19.13 | 7.81 | 30 |
| 8 | `sae_01112` | `failed_half_b_verification` | Place names and country/region abbreviations | 0.667 | 5.33 | 20.13 | 8.24 | 29 |
| 9 | `sae_02108` | `llm_unnameable` | UNNAMEABLE | — | 5.32 | 19.71 | 7.61 | 30 |
| 10 | `sae_00064` | `failed_half_b_verification` | Capitalized proper-noun/title tokens in na... | 0.667 | 5.32 | 19.49 | 8.09 | 30 |
| 11 | `sae_01240` | `llm_unnameable` | UNNAMEABLE | — | 5.31 | 19.04 | 8.79 | 30 |
| 12 | `sae_02126` | `failed_half_b_verification` | Parenthetical acronym / initialism fragments | 0.667 | 5.31 | 21.07 | 8.69 | 30 |
| 13 | `sae_02074` | `llm_unnameable` | UNNAMEABLE | — | 5.31 | 18.78 | 7.30 | 30 |
| 14 | `sae_03475` | `llm_unnameable` | UNNAMEABLE | — | 5.30 | 17.92 | 7.41 | 30 |
| 15 | `sae_00132` | `llm_unnameable` | UNNAMEABLE | — | 5.30 | 17.90 | 7.68 | 30 |

### Inspection Previews (Top Flagged Unnameables)

#### 1. `sae_03173` (coherence=5.77, kurtosis=27.43, unique_docs=30, reason=`failed_half_b_verification`)
- **Failed LLM hypothesis:** Person surname tokens in biographical openings — _The axis fires on subword/whole tokens that are parts of personal surnames (Prydz, Ejaz, Nautiyal, Bronner, Millen, LeWine, Clark, Woods) typically appearing in encyclopedic 'X is a ...' biographical introductions, and stays near zero on pronouns, common words, and non-name symbols._
- `act=3.095` (`fineweb_web_128`): - Eric Prydz - Essential Mix 2011 (Live from Creamfields) Artwork Eric Pry[[dz]] Official on September 03, 2011 13:27 - Snoop Lion - Lighters Up (Rell the Soundbender Remix) [Thissongissick.com Premiere] [Free Downloa...
- `act=2.562` (`fineweb_edu_59`): ...study demonstrates that we can create a potent but safe version of a vaccine that utilizes the strategy of immune response shaping to prevent Alzheimer's-related pathologies and memory deficits," said William B[[ow...
- `act=2.496` (`fineweb_web_640`): ...y underrepresented groups to succeed - Balancing a demanding career as a lawyer with a writing life This talk was recorded on November 6, 2013 and was sponsored by Law Womens' Caucus and APALSA. - Title: Helen [[Wa...
- `act=2.276` (`fineweb_edu_5`): Not Just for Kids The Hunt for Falling Leaves... Nature's Color on the Ground by Mary Catherine [[Ball]] Being a reporter, I am always looking for an adventure. Last week, I found one. I left work to go on a simple jo...

#### 2. `sae_00961` (coherence=5.45, kurtosis=20.27, unique_docs=30, reason=`failed_half_b_verification`)
- **Failed LLM hypothesis:** Temporal and discourse adverbial markers — _The direction rises on temporal/frequency adverbs and discourse connectives that frame narrative progression or qualification (later, typically, generally, before long, as it happens, just as, fast-forward), while it stays near zero on content nouns, pronouns, negation, and subword fragments inside flat definitional clauses._
- `act=2.457` (`fineweb_edu_783`): ...he human papilloma virus and its relation to cervical cancer. The prize comes 25 years after Barré-Sinoussi and Montagnier, working at the Pasteur Institute in Paris, published their paper identifying what was [[la...
- `act=2.309` (`fineweb_web_251`): As many entrepreneurs know, launching a startup can be daunting and expensive. [[Fortunately]], with Adeo Ressi’s 10-step plan, you won't have to tap out your mental and fiscal resources. While there is no magic formu...
- `act=2.202` (`fineweb_web_647`): ...the admissions process. My first interaction with Abdul took place at a reception for admitted students in New York. His enthusiasm for the start of his graduate studies was extraordinary and contagious. As it [[ha...
- `act=1.895` (`fineweb_web_299`): ...anding, and he's starting to get that characteristic hacking cough. Surely, I thought in my fever-fogged brain, out of all that glorious time off, some of my patients would deliver in my absence. Much to their [[de...

#### 3. `sae_01147` (coherence=5.43, kurtosis=19.86, unique_docs=30, reason=`failed_half_b_verification`)
- **Failed LLM hypothesis:** Subword tokens containing punctuation (hyphens, slashes, asterisks) — _The axis fires when the measured subword token embeds a punctuation character — hyphen in hyphenated compounds/names (Kabat-Zinn, Ban Ki-Moon, safe-haven, Del-Tones, psycho-social), a slash (pinyon/juniper), an asterisk (M*A*S*H), a period in an abbreviation (J.]), or a hyphen in a URL slug — whereas low activations are purely alphabetic subwords (trading, cheese, not, el, ese)._
- `act=2.318` (`fineweb_edu_655`): ...tices combined may provide more objectivity from which to view these unpleasant things. MBCT's main technique is based on the Mindfulness-Based Stress Reduction (MBSR) eight week program, developed by Jon Kabat[[-Z...
- `act=1.959` (`dolly_618`): Mohandas Karamchand Gandhi was born on 2 October 1869 into a Gujarati Hindu Modh Bania family in Porbandar (also known as Sudamapuri), a coastal town on the Kathi[[aw]]ar Peninsula and then part of the small princely ...
- `act=1.869` (`dolly_628`): ...cientific research and studies. Observation is critical to scientific research and activity, and as such, observer bias may be as well. When such biases exist, scientific studies can result in an over- or under[[es...
- `act=1.852` (`fineweb_edu_784`): ...Defense), - Naval Facilities Engineering Command (Department of Defense), - Office of Insular Affairs (Department of the Interior), - Office of Naval Intelligence (Department of Defense), - United States Board [[on...

#### 4. `sae_03217` (coherence=5.38, kurtosis=20.21, unique_docs=30, reason=`llm_unnameable`)
- `act=2.135` (`fineweb_edu_498`): Please Note: By clicking a link to any resource listed on this page, you will be [[leaving]] the KidsHealth site. Sickle Cell Disease Association of America This group provides education, advocacy, and other initiativ...
- `act=1.769` (`fineweb_edu_466`): |Skip Navigation Links| |Exit [[Print]] View| |Oracle Solaris Administration: ZFS File Systems Oracle Solaris 11 Information Library| This chapter provides step-by-step instructions on setting up a basic Oracle Solari...
- `act=1.694` (`fineweb_edu_532`): Filed [[under]]WebMD News For more trusted health news and information, visit CBS Denver's Researchers have revealed a simple trick that may help athletes keep their cool during a game’s high-pressure moments. Their a...
- `act=1.639` (`fineweb_web_25`): Chat Box Chicks ~ Welcoming the New Year! View Single [[Post]] 02-10-2013, 03:02 PM Join Date: Sep 2006 Does anyone have the long rectangle nesties? They're on my wish list but I'm wondering if I'd really make use out...

#### 5. `sae_00693` (coherence=5.36, kurtosis=21.77, unique_docs=28, reason=`llm_unnameable`)
- `act=2.362` (`fineweb_edu_437`): Erythritol is a sweetener made from sugar [[al]]cohols, manufactured to provide a low-calorie substitute for sugar trade, so it is a good alternative when used to sweeten foods without consuming many calories. However...
- `act=2.346` (`fineweb_web_742`): ...g her lips and peeing outside. These photos were shot by her girlfriend in the woods near Seattle. She's lived in rural Western Washington her whole life and loves listening to Fleetwood Mac (especially Stevie [[N]...
- `act=2.337` (`fineweb_edu_192`): ...1709 at the site of present-day San Antonio. There is no indication that they had been displaced from some other area and had migrated into southern Texas. Sulujams are said to have entered Mission San José y [[San...
- `act=2.317` (`dolly_182`): Malcolm X (born Malcolm Little, later el-Hajj Malik [[el]]-Shabazz; May 19, 1925 – February 21, 1965) was an American Muslim minister and human rights activist who was a prominent figure during the civil rights moveme...

#### 6. `sae_00955` (coherence=5.35, kurtosis=18.91, unique_docs=30, reason=`failed_half_b_verification`)
- **Failed LLM hypothesis:** Concrete physical nouns (objects, substances, foods) — _The direction rises on complete common nouns naming tangible entities—physical objects, substances, foods, and people (backpacks, materials, coupons, peanuts, water, potatoes, miners, prison)—while staying near zero on subword fragments, phonetic symbols, function words, and abstract verbal nouns (ch, el, ː, not, trading)._
- `act=2.221` (`fineweb_edu_291`): The Basics of Home Canning I never missed the signs of summer coming to a close while I was growing up: shopping for school clothes, getting backpack[[s]] and pencils together...and the smell of boiling tomatoes, hot ...
- `act=1.947` (`fineweb_edu_231`): - Types of home dialysis - Daily HHD - Nocturnal HHD - Standard HHD - News & events - Message boards - For professionals - About us ...everything you need to know about doing dial[[ysis]] at home. Here we present a ch...
- `act=1.802` (`dolly_535`): ...rise kabaddi as a competitive sport, with the first organized competitions occurring in the 1920s, their introduction to the programme of the Indian Olympic Games in 1938, the establishment of the All-India Kab[[ad...
- `act=1.797` (`dolly_586`): ...is usually served hot, although chilled or iced coffee is common. Coffee can be prepared and presented in a variety of ways (e.g., espresso, French press, caffè latte, or already-brewed canned coffee). Sugar, [[sug...

#### 7. `sae_01486` (coherence=5.34, kurtosis=19.13, unique_docs=30, reason=`llm_unnameable`)
- `act=2.133` (`fineweb_edu_135`): ...orrhoea has provoked alarm around the world, and there are no new classes of antibiotics in development. In this week's Scrubbing Up column, Peter Greenhouse of the British Association for Sexual Health & HIV ([[BA...
- `act=1.830` (`fineweb_edu_695`): ...f South Africans try to evict perceived “illegals” from Alexandra township, blaming them for increased crime, sexual attacks and unemployment. The campaign, lasting several weeks, is known as “Buyelekhaya” (Go [[ba...
- `act=1.780` (`dolly_3`): Lollapalooza /ˌlɒləpə[[ˈ]]luːzə/ (Lolla) is an annual American four-day music festival held in Grant Park in Chicago. It originally started as a touring event in 1991, but several years later, Chicago became its perma...
- `act=1.667` (`dolly_308`): Jorge Francisco Isidoro Luis [[Borg]]es Acevedo (/ˈbɔːrhɛs/; Spanish: [ˈboɾxes] (listen); 24 August 1899 – 14 June 1986) was an Argentine short-story writer, essayist, poet and translator, as well as a key figure in S...

#### 8. `sae_01112` (coherence=5.33, kurtosis=20.13, unique_docs=29, reason=`failed_half_b_verification`)
- **Failed LLM hypothesis:** Place names and country/region abbreviations — _Activation is high on tokens that are geographic entities or pieces of them — full toponyms (Ireland), subword fragments of place names (Cambridges'hire', CAN'B'ERRA), and country/region abbreviations (DE, UK, SA, BVI) — while low examples are ordinary content words or fragments with no locational reference._
- `act=2.567` (`fineweb_edu_498`): Please Note: By clicking a link to any resource listed on this page, you will be [[leaving]] the KidsHealth site. Sickle Cell Disease Association of America This group provides education, advocacy, and other initiativ...
- `act=1.911` (`fineweb_web_300`): ...reference. 1. About us 1.1 This Site is operated by Local World Ltd, a company registered in England under company number 08290481 with a registered office at PO Box 10177, 50 St George Street, Leicester LE1 8[[ED]...
- `act=1.888` (`dolly_358`): As an amateur, Fury represented both England and Ireland. Fury represented Ireland three times at international level. He was based out of the Holy Family Boxing Club in Belfast, Northern [[Ireland]], and later switch...
- `act=1.764` (`dolly_483`): Norman Alan Burges CBE (5 August 1911 – 4 October 2002), was an Australian botanist who became the first vice-chancellor of the New University of Ulster in Coleraine, Northern [[Ireland]]. He was born 5 August 1911, i...

#### 9. `sae_02108` (coherence=5.32, kurtosis=19.71, unique_docs=30, reason=`llm_unnameable`)
- `act=1.722` (`dolly_710`): ...ied in high school, whose visions urge him to take revenge. It was produced by Robert Yocum (Burning Sky Films), Shaun Sanghani (SSS Entertainment) and Jacky Lee Morgan. It had its world premiere at the Zurich [[Fi...
- `act=1.580` (`fineweb_edu_581`): From [[Sioux]] Falls to Rapid City, fire weather meteorologists are watching conditions closely. And until we receive widespread, heavy moisture they'll be monitoring what is known as the Keetch-Byram Drought Index or...
- `act=1.440` (`fineweb_web_157`): ...rayers, a man as decent and kind as Caleb didn't deserve a woman whose past was a lie. Caleb Chaney could see that Ellie Parrish was a woman with a troubled soul. But he could also see a woman with a heart big [[en...
- `act=1.411` (`fineweb_edu_272`): ...ic activities. Chile's industries largely process its raw materials and manufacture various consumer goods. The major products are copper and other minerals, processed food, fish meal, iron and steel, wood and [[wo...

#### 10. `sae_00064` (coherence=5.32, kurtosis=19.49, unique_docs=30, reason=`failed_half_b_verification`)
- **Failed LLM hypothesis:** Capitalized proper-noun/title tokens in names and headings — _The direction fires on capitalized words embedded inside proper names, brand names, document titles, or navigation/heading text (Sports, Information, Print, TechTarget, StyleCaster, RKO Radio, Regional Investment Framework), while remaining near zero on lowercase common words and function words in ordinary running prose (not, her, cheese), with only one capitalized legal-suffix exception ('Ltd')._
- `act=2.228` (`fineweb_web_26`): Tallahassee, FL ([[Sports]] Network) - An appearance in the 2013 MEAC-SWAC Challenge, a trip to Ohio State and five home games highlight the Florida A&M football schedule announced on Thursday. The Rattlers, who have ...
- `act=2.083` (`fineweb_web_98`): Baltimore, MD (Sports [[Network]]) - Ray Lewis danced one final time on the M&T Bank Stadium turf as the city of Baltimore celebrated the Ravens' victory in Super Bowl XLVII with a raucous celebration on Tuesday. An o...
- `act=1.993` (`fineweb_edu_341`): |Skip Navigation Links| |Exit Print View| |Creating and Administering Oracle Solaris 11 Boot Environments Oracle Solaris 11 [[Information]] Library| A boot environment is a bootable instance of the Oracle Solaris oper...
- `act=1.946` (`dolly_483`): ...rn 5 August 1911, in East Maitland, New South Wales, and took his first degree in MSc at the University of Sydney, then studied for his PhD in mycology at Emmanuel College, Cambridge. After a short period as a [[Re...
