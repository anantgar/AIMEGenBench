# Security

Treat generated Lean code and adapter output as untrusted. Execute certificates
in an isolated checker with appropriate filesystem, network, and resource
restrictions. The built-in Lean syntax vetter is a defense-in-depth measure.

Report suspected security defects privately to the project maintainer. Avoid
including credentials or unredacted provider artifacts.
