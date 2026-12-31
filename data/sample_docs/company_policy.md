# Delphi Analytics Corporate Operations & Data Policy

## Subscription Refund Policy

Customers who purchase an annual or monthly Delphi Analytics subscription are eligible for a full refund within 30 calendar days of the initial purchase date. Refund requests submitted after the 30-day window are prorated only in the event of a verified platform outage exceeding our service-level agreement.

Our published SLA guarantees 99.9% monthly uptime for production workspaces. If monthly availability falls below 99.9%, affected customers receive service credits applied automatically to their next billing cycle.

## Data Retention Schedule

Financial records, billing invoices, and tax audit documents are retained for 7 years to satisfy statutory accounting requirements. Records are stored in encrypted cold storage with restricted finance-team access after the first 24 months.

Temporary debug logs, request traces, and operational telemetry are retained for 90 days before automatic rotation and deletion. Sensitive credentials and API keys must never be written into application log files.

When a customer deletes an uploaded document or workspace, it is removed from active DuckDB storage within 24 hours. Encrypted disaster-recovery backups containing deleted items expire and are purged within 30 days.

## API Usage and File Upload Limits

Standard API keys are rate-limited to 120 requests per minute per workspace to protect shared compute resources. Clients that exceed the limit receive HTTP 429 responses and should retry using exponential backoff.

Uploaded research documents must not exceed 10 MB per file and must use an approved text format (PDF, TXT, or Markdown). Automated ingestion enforces strict UTF-8 decoding for plain text files and rejects encrypted or corrupted PDFs.

Workspace administrators must rotate API keys at least every 90 days and revoke unused keys immediately upon employee offboarding.
