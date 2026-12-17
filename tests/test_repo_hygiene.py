"""Nothing tracked in this repository may carry credentials or identify a particular cluster.

Run records and timelines are pulled from real clusters into runs/ and outputs/; this test is the
gate that keeps kubeconfigs, tokens, node names, volume names, private addresses and account
endpoints out of what gets committed. Patterns are assembled from fragments so this file passes.
"""
from pathlib import Path
import re
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "private key": "BEGIN [A-Z ]*PRIV" + "ATE KEY",
    "kubeconfig credential": "client-(key|certificate)-da" + "ta|certificate-authority-da" + "ta",
    "Cloudflare API token": "cf" + "at_[A-Za-z0-9]{20,}",
    "AWS access key": "AK" + "IA[0-9A-Z]{16}",
    "Hugging Face token": r"\bhf" + "_[A-Za-z0-9]{30,}",
    "GitHub token": "gh" + "p_[A-Za-z0-9]{30,}",
    "R2 account endpoint": "[0-9a-f]{32}" + r"\.r2\.cloudflarestorage\.com",
    "cluster API hostname": r"\.cloud\.together" + r"\.ai",
    "cluster node name": "gpu-preemptible-dp-" + "[a-z0-9]{5}-[a-z0-9]{5}",
    "private IPv4 address": r"\b10\.(?:\d{1,3}\.){2}\d{1,3}\b",
    "retained volume name": "donot" + "delete",
}


def tracked_files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [ROOT / name for name in out.decode().split("\0") if name]


class RepoHygieneTest(unittest.TestCase):
    def test_no_credentials_or_cluster_identifiers_are_tracked(self):
        files = tracked_files()
        if not files:
            self.skipTest("not a git checkout")
        compiled = {name: re.compile(rx) for name, rx in PATTERNS.items()}
        hits = []
        for path in files:
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for name, rx in compiled.items():
                m = rx.search(text)
                if m:
                    hits.append(f"{path.relative_to(ROOT)}: {name} ({m.group(0)[:24]}...)")
        self.assertEqual(hits, [], "tracked files must not carry credentials or cluster identifiers")

    def test_kubeconfig_names_are_ignored(self):
        ignore = (ROOT / ".gitignore").read_text()
        self.assertIn("kubeconfig*", ignore)
        self.assertIn(".env", ignore)


if __name__ == "__main__":
    unittest.main()
