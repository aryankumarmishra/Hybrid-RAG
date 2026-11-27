# Change management

## Canary rollout
The standard canary rollout sends 10 percent of traffic to the new version for 20 minutes. The release owner reviews critical error rate and P95 request latency before promoting the rollout.

## Rollback trigger
Roll back the canary rollout if the critical error rate exceeds two percent for five consecutive minutes. The release owner records the deployment identifier in the incident notes.

## Emergency approval
An emergency production change requires approval from the on-call manager. Review the emergency change at the next operations meeting.
