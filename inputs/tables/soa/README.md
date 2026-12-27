# SOA mortality tables

These are the Society of Actuaries' published mortality tables, kept here
unchanged in the XTbML format the SOA distributes on its Mortality and Other
Rate Tables site, [mort.soa.org](https://mort.soa.org). Each file is
`t<table id>.xml`, and `catalog.json` lists every table with its name, its age
basis and what it is used for.

| Tables | SOA ids | Used for |
|---|---|---|
| 2017 CSO (loaded), composite and smoker distinct, male and female, ANB, select and ultimate | 3287–3288, 3291–3294 | Statutory life valuation and nonforfeiture (VM-M 1.H, VM-20 3.C.1, VM-02) |
| 2001 CSO, composite and smoker distinct, male and female, ANB, select and ultimate | 1136–1141 | Statutory life valuation and nonforfeiture for issues before the 2017 CSO applies (VM-M 1.G, VM-20 3.C.1.a, VM-02 4.A.1) |
| 2015 VBT, smoker distinct and unismoke, male and female, ANB, select and ultimate | 3265–3268, 3273–3274 | Best-estimate life mortality (VM-M 2.B) |
| 2012 IAM Period, male and female | 2585–2586 | With Scale G2, the 2012 IAR: statutory individual annuity mortality (VM-M 1.J) |
| Projection Scale G2, male and female | 2583–2584 | Improvement for the 2012 IAR and the 2012 IAM |
| 2012 IAM Basic, male and female | 2581–2582 | Best-estimate individual annuity mortality (VM-M 2.C) |
| 1994 GAM Static, male and female | 834–835 | With Scale AA, the 1994 GAR: group annuity mortality (VM-M 1.L) |
| Projection Scale AA, male and female | 923–924 | Improvement for the 1994 GAR |
| Pri-2012 employee, retiree and contingent survivor, male and female | 3531–3536 | Best-estimate pension mortality |
| Pri-2012 employee, retiree and contingent survivor, blue collar and white collar, male and female | 3547–3558 | Best-estimate pension mortality where the member's collar is known |
| Scale MP-2021, male and female | 3611–3612 | Best-estimate pension and annuity improvement |

`amw.assumptions.soa` reads the files; an assumption set's `manifest.json`
names the tables it uses (see `docs/data-dictionary.md`). To add a table, save
`https://mort.soa.org/data/t<id>.xml` here and put its id in `catalog.json`.

Downloaded on 2026-12-22 and 2026-12-23. The tables belong to the Society of
Actuaries, which provides them as is and asks users to verify them for their own
use ([Terms of Use](https://mort.soa.org/TermsOfUse.aspx)). This project's license
does not cover them, and the SOA has not reviewed or endorsed it.
