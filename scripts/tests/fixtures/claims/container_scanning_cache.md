
!!! tip "Caching Trivy's vulnerability database"
    Trivy downloads its database on first run. Cache `~/.cache/trivy`
    between workflow runs to cut scan time from ~30s to <5s.
