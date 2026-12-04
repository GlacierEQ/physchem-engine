# Third-Party Notices and Attribution

`physchem-engine` transcribes and adapts verified scientific routines from the
following permissively licensed open-source repositories. Every upstream
`LICENSE` file and source file was inspected directly before adaptation.

## 1. poliastro/poliastro (MIT License)

- Source: https://github.com/poliastro/poliastro
- Files inspected (2026-12-04):
  - `src/poliastro/_math/special.py` (`stumpff_c2`, `stumpff_c3`)
  - `src/poliastro/core/propagation/vallado.py` (`vallado`)
- Adapted in: `src/physchem_engine/physics/universal.py`
- Copyright notice:

```text
The MIT License (MIT)

Copyright (c) 2012 Juan Luis Cano Rodríguez, Jorge Martínez Garrido, and the poliastro development team
```

## 2. CalebBell/thermo (MIT License)

- Source: https://github.com/CalebBell/thermo
- Files inspected (2026-12-04):
  - `thermo/eos.py` (`PR` Peng-Robinson constants and thermodynamic benchmark values)
- Adapted in: `src/physchem_engine/chemistry/eos.py`
- Copyright notice:

```text
MIT License

Copyright (C) 2016, 2017, 2018, 2019, 2020, Caleb Bell <Caleb.Andrew.Bell@gmail.com>
```

## 3. bjodah/chempy (BSD-2-Clause License)

- Source: https://github.com/bjodah/chempy
- Files inspected (2026-12-04):
  - `chempy/kinetics/eyring.py` (`eyring_equation`)
  - `chempy/electrolytes.py` (`ionic_strength`, `A`, `B`, `limiting_log_gamma`, `extended_log_gamma`, `davies_log_gamma`)
- Adapted in: `src/physchem_engine/chemistry/kinetics.py`, `src/physchem_engine/chemistry/electrolytes.py`
- Copyright notice:

```text
Copyright (c) 2015-2025, Björn Dahlgren
All rights reserved.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
```
