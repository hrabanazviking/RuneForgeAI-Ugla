# Llama family -- agent notes

- Family libraries may depend on gufo_core and on each other (declared
  in each `library.json`), never on a model directory.
- Every architecture parameter is read from the file's own metadata
  (dossier rule L-4). No hard-coded llama constants.
