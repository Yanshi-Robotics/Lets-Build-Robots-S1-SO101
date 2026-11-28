# Contributing to Let's Build Robots — Season 1 (SO-101)

Thank you for contributing to the open-source SO-101 robotics curriculum and VLA engineering stack!

## Pull Request Checklist

1. **Keep published lesson paths stable**: Do not rename or move paths referenced by existing lessons (`Bringup/`, `Teleop/`, `Cartesian/`, `Cameras/`, `ACT-1-Pick/`, `VLA/`, `notebooks/`).
2. **Never commit local hardware identities or secrets**:
   - Keep `calibration/`, `cameras.json`, `cameras.*.json`, `models/`, `.venv/`, `records/`, and any API tokens outside Git.
   - Zero `/home/<user>/`, `/Users/<user>/`, or `/dev/v4l/by-path/pci-...` strings in tracked code, configs, or docs.
3. **Verify offline tests before opening a PR**:
   ```bash
   python tests/test_bringup.py
   python -m unittest VLA/rollout/test_safe_episode_runner.py -v
   python docs/check_readme.py
   ```
4. **Use clear English commit messages** following Conventional Commits (`feat(...)`, `fix(...)`, `docs(...)`, `test(...)`).
5. **Separate evidence layers**: Clearly distinguish offline CPU/simulation checks from physical SO-101 hardware validation. Never claim robot acceptance from software tests alone.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
