# How far can the reference answers be trusted?

I (Claude) compared 50 of the 364 reference answers with the pages marked as correct: 25 about visuals and 25 about text. For the visual ones I looked at up to 4 page pictures each; for the text ones I read the passages closest to the answer. Doubtful ones were checked against all their pages.

**Result: 3 of 50 are wrong, 3 more are partly unsupported, 44 are fine.**

| Question id | Verdict | Why |
|---|---|---|
| 129 | Wrong | Gives study start dates as submission deadlines, and the slide doesn't mark the fertility study as needing SEND |
| 166 | Wrong | Says heroin deaths peaked around 2010; the chart shows them rising about fivefold by 2017 |
| 334 | Wrong | Says "Tragedy of the Commons"; page 1538 says this of the Prisoner's Dilemma |
| 81 | Partly | "Fourfold since 2002" is all drug deaths, not opioid deaths |
| 205 | Partly | The slides don't link product guidances and the Pre-ANDA program to partnerships |
| 275 | Partly | The slides credit decentralized trials, not real-world evidence, with better inclusivity |

**What this means for scoring answers**

- Leave out 129, 166 and 334, or a correct answer would be counted as wrong.
- About 6% of the other answers may be wrong too (with 50 checked, anywhere from 2% to 16%). So a perfect system would score around 94%, not 100%.
- When a model disagrees with the reference, look at the page before calling the model wrong.
