# licenses/evidence

License evidence archived for `configs/data_registry.yaml`:

- `bright_README_<YYYY-MM-DD>.md` + `.sha256` — written by `python -m dmgcd.licenses check-upstream`
  (copy of the HF dataset card of `Kullervo/BRIGHT` on that date).
- Author e-mails / written confirmations (e.g. La Palma commercial use): save as
  `<source-id>_<YYYY-MM-DD>.<ext>`, compute `sha256` (`python -c "from dmgcd.io_utils import sha256_file; print(sha256_file('FILE'))"`)
  and put it into the matching `evidence[].sha256_local` entry of the registry.
