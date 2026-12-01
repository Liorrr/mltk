# Commercial use & support — mltk

**Package:** `pip install "mlspec[cli]"` · **Import/CLI:** `mltk`  
**Repo:** https://github.com/Liorrr/mltk  
**Contact:** lior1cc@gmail.com

## Community license (free)

mltk is under the [Elastic License 2.0](../LICENSE) (ELv2).

**Free without talking to us:**

- Internal use in your company (any size)
- Running mltk on your own models, data, and pipelines
- Evaluation and open-source development that does not re-offer mltk as a service

## When you need a commercial license

Reach out when you:

1. **Host mltk as a service** for third parties (TaaS, MLOps platform, SaaS where customers invoke mltk)
2. **Embed / redistribute** mltk in a commercial product you sell
3. Deliver **paid training or consulting** where mltk is a central deliverable

Details: [LICENSE-COMMERCIAL](../LICENSE-COMMERCIAL).

## What we sell (when legal/financial infra is ready)

> **Build / interest mode:** Formal invoicing opens after **Osek Patur** (Israeli exempt dealer) + banking. Until then: install free OSS, email for commercial *interest* only — no online checkout.

| Offer | Price guide | Turnaround | What you get |
|-------|-------------|------------|--------------|
| **Commercial license** | From $499/yr (small embed) · custom for SaaS | 3–10 days | Written license terms, use-case scoped |
| **Priority support retainer** | $150/hr or $1,200/mo (8h pool) | Ongoing | Slack/email, bug prioritization, integration help |
| **ML test pilot** | $990 fixed (1 week) | 5 business days | Scan + pytest suite scaffold for *your* repo (1 pipeline) |
| **GitHub Sponsors** | Any | When listing enabled | Funds OSS maintenance |

Email subject lines:

- `mltk commercial interest — [Company]`
- `mltk pilot — [repo or stack]`
- `mltk sponsor / partnership`

## How to get a license

1. Email **lior1cc@gmail.com** with: company, use case (1–2 paragraphs), expected scale (seats / traffic).
2. We confirm ELv2 vs commercial need (no hard sell if free use fits).
3. When Osek Patur / banking are ready: invoice (manual transfer) — **not** Stripe until configured.
4. License PDF + optional support SLA.

## Install path (honest)

```bash
pip install "mlspec[cli]"   # published distribution name; cli provides the mltk command
python -c "import mltk; print(mltk.__version__)"
mltk list                   # discover assertions
```

## Not legal advice

License questions for *your* counsel if you redistribute at scale. We clarify intent; we are not your lawyer.
