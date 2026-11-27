# Release checklist

## Verification gate
A release candidate must pass the API smoke tests before it can enter production. The workflow then attaches build provenance and the integrity digest to the release.

## Deployment freeze
The deployment freeze begins at 16:00 UTC on the last business day of each month. Customer-facing releases resume on the next business day.

## Release ownership
Each production release needs a named release owner and a second reviewer. The second reviewer records approval in the deployment ticket.
