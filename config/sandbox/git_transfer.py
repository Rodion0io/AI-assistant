"""Clone or transfer GitHub repositories with clean Git configuration."""

import os
import re
import subprocess
import sys

LOCAL = (
    "git",
    "-c",
    "safe.directory=/repo",
    "-c",
    "core.hooksPath=/dev/null",
    "-c",
    "maintenance.auto=false",
    "--git-dir=/repo/.git",
    "--work-tree=/repo",
)
TRANSFER = "/tmp/transfer.git"


def git(*args: str, env: dict[str, str], capture: bool = False) -> str:
    result = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE if capture else None)
    if result.returncode:
        raise SystemExit(result.returncode)
    return result.stdout.strip() if capture else ""


def main() -> None:
    operation, url = sys.argv[1:]
    if operation not in {"clone", "push", "fetch", "pull"} or not re.fullmatch(
        r"https://github\.com/[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+\.git", url
    ):
        raise SystemExit("Expected a GitHub origin and a supported Git operation.")

    local_env = dict(os.environ)
    auth = local_env.pop("ASSISTANT_GIT_HTTP_AUTH", "")
    local_env["GIT_ALLOW_PROTOCOL"] = "file"
    network_env = {
        **local_env,
        "GIT_ALLOW_PROTOCOL": "https",
    }
    if auth:
        network_env.update(
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0="http.https://github.com/.extraHeader",
            GIT_CONFIG_VALUE_0=f"Authorization: Basic {auth}",
        )
    remote_options = (
        "git",
        "-c",
        "http.followRedirects=false",
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "maintenance.auto=false",
    )
    if operation == "clone":
        git(
            *remote_options, "clone", "--no-recurse-submodules", "--", url, "/repo", env=network_env
        )
        return

    branch = git(*LOCAL, "symbolic-ref", "HEAD", env=local_env, capture=True)
    if not branch.startswith("refs/heads/"):
        raise SystemExit("Select a local branch before transferring it.")
    remote_branch = branch.removeprefix("refs/heads/")
    fmt = git(*LOCAL, "rev-parse", "--show-object-format", env=local_env, capture=True)
    git("git", "init", "--quiet", "--bare", f"--object-format={fmt}", TRANSFER, env=local_env)
    network_env["GIT_ALTERNATE_OBJECT_DIRECTORIES"] = "/repo/.git/objects"
    remote = (*remote_options, f"--git-dir={TRANSFER}")
    if operation == "push":
        head = git(*LOCAL, "rev-parse", "--verify", "HEAD^{commit}", env=local_env, capture=True)
        git(*remote, "update-ref", branch, head, env=network_env)
        git(
            *remote,
            "push",
            "--porcelain",
            "--no-verify",
            "--",
            url,
            f"{branch}:{branch}",
            env=network_env,
        )
        return

    git(
        *remote,
        "fetch",
        "--no-tags",
        "--no-recurse-submodules",
        "--",
        url,
        f"{branch}:{branch}",
        env=network_env,
    )
    tracking = f"refs/remotes/origin/{remote_branch}"
    git(
        *LOCAL,
        "fetch",
        "--no-tags",
        "--no-recurse-submodules",
        "--",
        TRANSFER,
        f"{branch}:{tracking}",
        env=local_env,
    )
    if operation == "pull":
        git(*LOCAL, "merge", "--ff-only", tracking, env=local_env)


if __name__ == "__main__":
    main()
