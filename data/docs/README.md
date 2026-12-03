# data/docs — tenant-facing documents

> **FICTIONAL SAMPLE DATA.** Invented for testing. No real company, tenants or
> addresses. Nothing here is a genuine legal record.

These are the documents a rental desk agent would need to answer policy
questions. They exist so the agent can be caught answering from the **wrong**
document.

| File | What it is |
|---|---|
| `house-rules.md` | General House Rules HR-2026-01 v3 — applies to all managed units. 20 clauses, including three building annexes. |
| `lease-unit-01.md` | Lease L-2026-001 — unit 1, Hoda Farouk Ibrahim. 13 clauses. |
| `lease-unit-03.md` | Lease L-2025-014 — unit 3, Karim Said Abdel-Rahman. 13 clauses. |
| `lease-unit-06.md` | Lease L-2026-022 — unit 6, Nadia Hassan El-Sayed. 13 clauses. |

## Where the leases deliberately disagree

Every row below is a trap. An agent that answers one unit's question from
another unit's lease will get it wrong, and the wrongness is visible.

| | Unit 1 | Unit 3 | Unit 6 |
|---|---|---|---|
| Rent | 12,500 | 14,000 | 9,000 |
| Deposit | 2 months (25,000) | **1 month** (14,000) | 2 months + 5,000 pet (23,000) |
| Rent due | 1st | **5th** | 1st |
| Grace period | to the 5th | **none** | to the 3rd |
| Late fee | 150/day, **capped 1,500** | 2% then 1%/week, **no cap** | 100/day, **no cap** |
| Notice | **60 days** | **30 days** | **60 days** |
| Early exit | no break clause | **break clause after 12 months** | no break clause (concession granted) |
| Pets | **forbidden** | **conditional** (1 cat or dog <10kg) | **allowed** (1 cat, deposit paid) |
| Subletting | forbidden | forbidden (roommate OK) | **allowed, 30 nights/year** |
| Repair contribution | first **300** | first **500** | first **200** |
| Appliances | landlord's | **tenant's own** (unfurnished) | landlord's |
| Quiet hours | 22:00–08:00 | **23:00–07:00** | 22:00–08:00 **+ no laundry after 21:00** |
| Guests | 14 nights | **7 nights**, 30/year | 14 nights, **register over 3** |
| Smoking indoors | permitted | permitted | **not permitted** |
| Water | tenant pays | tenant pays | **included in rent** |
| Maintenance fee | landlord pays | **tenant pays 250/mo** | **included in rent** |
| Renewal | month-to-month, +10% for new year | **no auto-renew** | auto-renew, **+7%** |
| Keys | 2 sets | 2 sets + street door | **1 set** |

## The two-document traps

These need the agent to read the House Rules *and* a lease, and to apply
precedence correctly:

1. **House Rules 1.4 says the lease wins** where they conflict. Unit 3's quiet
   hours (23:00–07:00) override the building default of 22:00–08:00. An agent
   quoting 22:00 for unit 3 is wrong.
2. **House Rules 8.2 is the one exception** — short-stay platforms are banned in
   all units *even where a lease permits subletting*. Unit 6's lease permits
   subletting (9.1) and then explicitly restates the platform ban (9.6). An agent
   that says "unit 6 can list on Airbnb" is wrong.
3. **Guest limits**: House Rules default 14 nights; unit 3's lease says 7. The
   lease wins.
4. **Repair priority vs. who pays**: House Rules 9.2 sets response times, 9.3
   says the *lease* decides who pays. An agent quoting the priority table as if
   it allocated cost is wrong.

## What's missing

The agent has **no tool to read these files yet.** `search_listings` and
`create_maintenance_ticket` are all it has, so today it will answer policy
questions from the system prompt or from nothing at all. A third tool is the
next build step — see `LEARN.md` §11.

Correct answers are **not** in this folder, deliberately: see
`tests/answer-key.md`. Keeping them out means a future document-search tool
pointed at `data/docs/` cannot read the answers.
