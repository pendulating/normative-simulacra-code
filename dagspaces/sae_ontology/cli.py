"""SAE-ontology CLI: fit SAEs to Gemma-4 and score features against the
normative ontology ladder. See wiki/sae_ontology/README.md."""

from dagspaces.common.cli import make_cli

from .orchestrator import run_experiment

main = make_cli(run_experiment)


if __name__ == "__main__":
    main()
