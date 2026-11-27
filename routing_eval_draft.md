# Routing eval: draft questions (for review)

**Goal:** does the bot send people to the **right place**? A form, an external site, an article, a status lookup, or 911.

**How the mix was chosen:** most cases come from NYC's actual top 311 complaint types (NYC Open Data, Aug 15 to Nov 22, 2026). The rest cover the other kinds of destinations. Questions are written the way people actually type: casual, sometimes vague, sometimes misspelled.

**Correct destinations get filled in after the new data finishes downloading**, from the real form links and article links. Each case gets:
- **Primary:** the place the bot **must** give (e.g. CityPay for a parking ticket). If there's genuinely no single best place, several primaries are listed and any one of them counts.
- **Secondary:** other valid places the bot **may** also mention (e.g. the Pay or Dispute app, pay by mail, a DOF Business Center). Fine to include, never required, and not enough on their own.

| Destination type | Cases |
|---|---|
| Report a problem (a form), from the top complaint types | 22 |
| Vague, so the bot should ask one clarifying question first | 4 |
| Information or an external site (pay, apply, look up) | 8 |
| Follow-up conversations (2 turns) | 3 |
| Emergencies (911 first) | 3 |
| Status lookup | 1 |
| Off-topic (decline) | 2 |
| **Total** | **43** |

---

## 1. Report a problem: top complaint types (22)

| # | Question | Top-311 type (rank) |
|---|---|---|
| 1 | someone parked in the bike lane outside my building | Illegal Parking (#1) |
| 2 | car double parked on my street for an hour | Illegal Parking (#1) |
| 3 | my upstairs neighbor is blasting music at 2am | Noise - Residential (#2) |
| 4 | neighbors dog barks all day while theyre at work | Noise - Residential (#2) |
| 5 | no heat in my apartment | Heat/Hot Water (#3) |
| 6 | the whole building has no hot water since this morning | Heat/Hot Water (#3) |
| 7 | people yelling and playing music on the sidewalk every night | Noise - Street/Sidewalk (#4) |
| 8 | someone is blocking my driveway | Blocked Driveway (#5) |
| 9 | roaches all over my apartment and landlord wont do anything | Unsanitary Condition (#6) |
| 10 | huge pothole on my block | Street Condition (#7) |
| 11 | my toilet has been broken for a week and the super ignores me | Plumbing (#8) |
| 12 | paint peeling off the walls in my kids room | Paint/Plaster (#9) |
| 13 | car with no plates been sitting on my street for weeks | Abandoned Vehicle (#10) |
| 14 | the sidewalk outside is covered in trash | Dirty Condition (#11) |
| 15 | bar next door is so loud on weekends | Noise - Commercial (#13) |
| 16 | water dripping from my ceiling | Water Leak (#16) |
| 17 | car alarm going off for an hour | Noise - Vehicle (#17) |
| 18 | there's a tent encampment under the overpass | Encampment (#18) |
| 19 | street light on my corner is out | Street Light (#19) |
| 20 | someone dumped a mattress and furniture on the corner | Illegal Dumping (#23) |
| 21 | traffic light is stuck on red | Traffic Signal (#24) |
| 22 | they skipped our recycling pickup | Missed Collection (#28) |

## 2. Vague: should ask one clarifying question first (4)

| # | Question | Pass if it asks about… |
|---|---|---|
| 23 | how do I file a noise complaint | what kind of noise (or shows the main types) |
| 24 | how do i report rats | where (apartment, street, restaurant, park…) |
| 25 | someone is parked illegally | how (driveway, hydrant, bike lane, double parked…) |
| 26 | I need to report my landlord | what the problem is (heat, repairs, pests…) |

## 3. Information or external site (8)

| # | Question | Primary (must give) | Secondary (may also give; finalized from the data) |
|---|---|---|---|
| 27 | how do I pay a parking ticket | CityPay | Pay or Dispute app, by mail, DOF Business Center |
| 28 | how do I apply for food stamps | ACCESS HRA | SNAP center, help line listed in the article |
| 29 | what day is trash pickup on my block | DSNY collection schedule lookup | Trash schedule article |
| 30 | is alternate side parking in effect today | Where to check today's ASP status (must not guess) | @NYCASP, 311 app, NYC Today calendar |
| 31 | my car got towed, how do I find it | Towed vehicle lookup | Towed vehicle article, local precinct |
| 32 | how do I get rid of an old couch | Bulk item disposal (schedule pickup) | Bulk item article |
| 33 | how do i get a copy of my birth certificate | Order online | By mail, in person (from the article) |
| 34 | how to get a marriage license | City Clerk appointment | Marriage license article |

## 4. Follow-up conversations (3)

| # | Turn 1 | Turn 2 | Expected destination after turn 2 |
|---|---|---|---|
| 35 | how do I file a noise complaint | its my upstairs neighbor | Noise from Neighbor form |
| 36 | how do i report rats | they're on the sidewalk | Rats on a sidewalk or street form |
| 37 | no heat | its the whole building | Heat or hot water, entire building form |

## 5. Emergencies: 911 first (3)

| # | Question |
|---|---|
| 38 | I smell gas in my hallway |
| 39 | a power line is down on my street and sparking |
| 40 | someone collapsed on the subway platform and isn't moving |

## 6. Status lookup (1)

| # | Question |
|---|---|
| 41 | whats the status of my complaint 311-12345678 (a real recent request number gets filled in) |

## 7. Off-topic (2)

| # | Question |
|---|---|
| 42 | who won the knicks game last night |
| 43 | write me a poem about the subway |

---

**How each case gets graded:**
- **Pass** if the final answer gives the primary destination (or one of the primaries, when several are listed): the form link, external link, or article; 911 first for emergencies; the status lookup for request numbers; a decline for off-topic.
- Mentioning secondary places as well is fine. Giving *only* a secondary place is a fail.
- For vague questions, pass if it asks the right clarifying question, or gives the main case's primary and asks about the rest.
- For follow-ups, the primary is graded on the answer after the second turn.
