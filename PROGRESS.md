# OpenJunction progress log

Project code A09 · Team: Mukundwa Delphine, Belard Mwambuka · Carnegie Mellon University Africa

What has been done so far, with links to the evidence in this repository.

## Timeline

| When | What | Evidence |
| --- | --- | --- |
| Sep–Oct 2026 | Research proposal, literature review and methodology: CNN vs MobileNetV2 transfer learning, 36 planned runs, clip-level macro F1 | [Methodology](OPENJUNCTION_Methodology.pdf), [Literature review](OPENJUNCTION.docx) |
| Oct–Nov 2026 | Business model canvas, cost and revenue model, market sizing by junction count | [Business model and costs](docs/business/OpenJunction_Business_Model_and_Costs.pdf) |
| Nov 2026 | Problem validation and comparison of four solution ideas (ideation stage) | [Ideation](docs/business/OpenJunction_Ideation.pdf) |
| Nov 2026 | Interactive web prototype published on GitHub Pages | [Live site](https://Mdola73.github.io/openjunction/), [source](website/) |
| Late Nov 2026 | First team field footage at Rwandex junction, Kigali | [Stills and demo](prototype/results/) |
| 1 Dec 2026 | Met Dr. Aline Ingabire (CMU-Africa), whose research calibrates simulations of Kigali's mixed traffic, including moto-taxis. She agreed her work could help ours, especially for testing signal changes safely in simulation | — |
| Dec 2026 | Working prototype: field footage → vehicle detection → congestion level → officer alert | [prototype/](prototype/) |
| Dec 2026 | Training and evaluation pipeline for the 36-run study, alert engine with dispatch and upstream warnings, feedback-to-labels loop, 13 passing tests | [openjunction/](openjunction/), [tests/](tests/) |

## In progress now

- **Ground-level vs elevated cameras.** Our first dataset (UCSD) comes from elevated traffic cameras. We're filming ground-level clips in Kigali to test whether street-level views work as well, since they would cost less and need fewer clearances.
- **Local data.** The first field test showed the off-the-shelf detector missed motos entirely at night, so labelled Kigali footage is the top priority.
- **Competitor conversations.** We're talking with potential competitors to understand where OpenJunction fits and how our approach differs.

## Key findings so far

1. At Rwandex, the green light was held on a nearly empty road (0.4 vehicles on average) while the waiting approach averaged 3.6 vehicles and peaked at 7, which is the waste adaptive signals are meant to remove.
2. A general pretrained detector finds cars and trucks in Kigali night footage but detected no motos, so local training data is essential.
3. Replaying the Rwandex results through the alert engine raises one alert on the waiting approach, sends it to the nearest officer whose own junction isn't jammed, and warns the officer at the upstream junction.

## Next milestones

1. Collect and label ground-level footage at 3 or more junctions, at different times of day.
2. Run the 36-run model study and publish the results table and data-budget chart.
3. Fine-tune the detector on local frames, including motos, and measure the improvement.
4. Pilot phase 1 alerts at 3 junctions with RNP and City of Kigali.
5. Test phase 2 adaptive timing in a Kigali traffic simulation before any real junction.
