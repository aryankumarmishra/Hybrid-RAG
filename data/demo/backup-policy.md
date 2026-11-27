# Backup policy

## Snapshot retention
Daily database snapshots are retained for 35 days. Monthly snapshots are kept separately in a low-cost storage class for 12 months.

## Restore exercises
The data reliability team runs a database restore exercise every quarter. The exercise verifies integrity by comparing record counts and a fixed set of application queries.

## Recovery objectives
The payments database has a four-hour recovery time objective and a fifteen-minute recovery point objective. Operators review the objectives after any major topology change.
