# Phase 2 report

**Edit the [combined final report](FINAL_REPORT.md).** It starts with a cover page containing spaces for all six names, student IDs, and GitHub usernames. The six task sections follow it in the same document.

Each person fills in their own task section in that combined report. Change headings/tables and add figures as needed. Use actual verified results, replace TODOs, and coordinate changes to shared sections in WhatsApp. Everyone chooses their own branch name.

## Export directly to PDF

From the repository root, install the optional report dependencies once:

```bash
python -m pip install -r requirements-report.txt
```

After editing the report, generate the PDF:

```bash
python scripts/export_phase2_report.py
```

Open `output/pdf/Phase_2_Report.pdf`. Run the same export command whenever the Markdown or images change. The exporter applies the college cover/logo, team table, A4 pages, blue headings, wrapped tables, inline images, and page numbers. No manual copying into Word is needed.

Complete shared sections and remove TODOs/example instructions before submission. The current output is a template preview, not a completed report. Keep the cover page-break marker. Insert actual image Markdown outside fenced examples; missing image files stop export with an error. Linked supporting files stay separate from the PDF.

Supported content: headings, paragraphs, lists, tables, local PNG/JPG images, captions, code blocks, and links. Raw HTML styling is ignored except for the cover separator; use Markdown for report content.

Pictures and supporting files go in [assets/](assets/README.md). Every task section in the combined report has image/caption and attachment examples.

See the [Phase 2 task guide](../../PHASE_2_README.md) for responsibilities and deadlines.
