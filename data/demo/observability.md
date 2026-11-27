# Observability standards

## Trace sampling
The service retains 100 percent of error traces and one percent of successful request traces. Engineers can raise the successful trace sampling rate for a short investigation.

## Log retention
Application logs are retained for 21 days. Security audit logs use a separate retention schedule managed by security operations.

## Latency alert
The API latency alert fires when P95 exceeds 750 milliseconds for ten consecutive minutes. The owner verifies the alert in the edge dashboard before declaring an incident.
