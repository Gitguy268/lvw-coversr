# Contributing

Thanks for helping with LvW-CoverSR.

By taking part you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security problems privately: see [SECURITY.md](SECURITY.md).

## Bad upscales

Open an [issue](https://github.com/Gitguy268/lvw-coversr/issues/new/choose) that says what kind of picture it was and what went wrong (ringing, smeared text, colour shift, blocks left in). Only attach pictures you made or that are CC0 or CC BY, with their source; never post someone else's album cover.

## Making a change

1. Fork the repository and create a branch from `main`.
2. Set up and rebuild the data (Apple silicon or Linux; pictures are downloaded, never committed):

   ```sh
   bash run.sh setup
   bash run.sh data
   ```

3. Train, score on the dev sets, then export and time it:

   ```sh
   bash run.sh train
   bash run.sh dev runs/v3/ema_15000.pt
   bash run.sh export runs/v3/ema_15000.pt
   bash run.sh bench
   ```

4. Choose checkpoints on `dev_cc` and `dev_text` only. The frozen sets (`eval_cc`, `eval_text`) are scored once on the final model; don't change them or the reject list to make a number go up.
5. Run the self-checks from the CI workflow and open a pull request with the template filled in.
