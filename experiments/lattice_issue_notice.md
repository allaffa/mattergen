> **Warning: known training-data issue.** ChemForceGen was very likely trained on distorted crystals, because the data loader returned
> the lattice transposed for many OMat24 structures. Results for ChemForceGen describe this checkpoint and should not be read as the
> limits of the method. MatterGen results, and the MLIP and DFT forces of the generated structures, are not affected.
> Details: [LATTICE_ISSUE.md](../../LATTICE_ISSUE.md).
