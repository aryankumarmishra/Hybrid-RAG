# Service onboarding guide

## Service catalog
Every new service must have an owner, an escalation policy and an on-call schedule in the service catalog. The platform team verifies these fields before the first production release.

## Health probes
The readiness probe checks availability of required dependencies. The liveness probe only checks whether the application process can respond.

## Capacity review
A capacity review is required when peak traffic exceeds 70 percent of tested throughput. Repeat the review after a major change in payload size.
