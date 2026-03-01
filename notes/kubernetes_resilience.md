# Kubernetes Resilience Patterns

Building resilient applications in Kubernetes requires a multi-layered approach that combines proper health checks, graceful degradation, and chaos engineering practices. This document captures key patterns I've learned for making Kubernetes deployments production-ready.

## Health Probes

Kubernetes provides three types of probes that are essential for resilience:

**Liveness Probes** tell Kubernetes whether your container is alive. If a liveness probe fails, Kubernetes will restart the container. This is crucial for recovering from deadlocks or corrupted state. A common pattern is to expose a `/healthz` endpoint that performs basic sanity checks. Be careful not to include dependency checks here—if your database is down, you don't want all your pods restarting in a cascade.

**Readiness Probes** indicate whether your container is ready to receive traffic. Unlike liveness probes, failing a readiness probe removes the pod from service endpoints without restarting it. This is perfect for handling temporary conditions like warming up caches or waiting for dependencies. I typically set readiness probes to check actual functionality, like being able to serve a simple request.

**Startup Probes** are newer and solve the problem of slow-starting containers. They disable liveness and readiness checks until the container has started successfully. This prevents Kubernetes from killing containers that legitimately take a long time to initialize.

## Circuit Breakers

Circuit breakers prevent cascade failures by stopping requests to failing services. When a service starts failing, the circuit "opens" and requests fail fast instead of timing out. After a cooldown period, the circuit enters a "half-open" state where it allows a few test requests through. If those succeed, the circuit closes and normal operation resumes.

In Kubernetes, you can implement circuit breakers at multiple levels. Service meshes like Istio provide circuit breaking out of the box. For application-level control, libraries like resilience4j (Java) or pybreaker (Python) work well. The key parameters to tune are failure threshold, timeout duration, and recovery time.

## PodDisruptionBudgets

PodDisruptionBudgets (PDBs) protect your application during voluntary disruptions like node drains or cluster upgrades. A PDB specifies the minimum number of pods that must remain available (minAvailable) or the maximum number that can be unavailable (maxUnavailable) during disruptions.

For example, if you have 5 replicas and set `minAvailable: 3`, Kubernetes will ensure at least 3 pods are running before allowing any voluntary disruption. This prevents scenarios where a cluster upgrade takes down all your pods simultaneously.

## Chaos Engineering

Chaos engineering is the practice of intentionally injecting failures to test system resilience. Tools like Chaos Monkey, Litmus, and Chaos Mesh can randomly kill pods, introduce network latency, or simulate resource exhaustion.

The key principle is to run chaos experiments in production (carefully!) because that's where real complexity lives. Start small—maybe kill one pod per hour—and gradually increase the blast radius as confidence grows. Always have observability in place before running chaos experiments so you can see what breaks.

## Resource Management

Proper resource requests and limits are foundational to resilience. Requests guarantee resources for your pod, while limits prevent runaway containers from affecting neighbors. I recommend setting requests based on actual usage (use metrics!) and limits at 2-3x the request to handle bursts.

Quality of Service (QoS) classes in Kubernetes determine eviction priority. Pods with equal requests and limits get "Guaranteed" QoS and are evicted last. This matters during node pressure situations.
