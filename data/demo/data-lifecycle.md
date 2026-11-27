# Data lifecycle standard

## Export expiration
Temporary customer data exports expire after 72 hours. The daily cleanup job invalidates old download links and deletes their backing objects.

## Deletion verification
A customer deletion request is verified by matching its ticket ID with a signed deletion receipt. The compliance team keeps the receipt under the audit retention schedule.

## Archived records
Archived billing records are retained for seven years. The finance records custodian approves retrieval from the archive.
