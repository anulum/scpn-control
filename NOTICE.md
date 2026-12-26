# NOTICE -- Licensing

© Concepts 1996–2026 Miroslav Šotek. All rights reserved.
© Code 2020–2026 Miroslav Šotek. All rights reserved.
Contact: www.anulum.li | protoscience@anulum.li

## License

SCPN Control is licensed under the GNU Affero General Public License v3.0
or later (AGPL-3.0-or-later). See [LICENSE](LICENSE) for the full text.

Commercial licensing is available for organisations that cannot use AGPL.
Contact protoscience@anulum.li for terms.

## Usage Clarification

| Use Case | License |
|----------|---------|
| Academic research | AGPL-3.0-or-later (free, share modifications) |
| Internal simulation | AGPL-3.0-or-later (free, share modifications if distributed) |
| SaaS / cloud service | AGPL-3.0-or-later (must share source of modified versions) |
| Embedded in closed-source product | Commercial license required |
| Commercial support / custom builds | Contact protoscience@anulum.li |

## Third-Party Components

| Component | License | Role |
|-----------|---------|------|
| NumPy | BSD-3-Clause | Runtime dependency |
| SciPy | BSD-3-Clause | Runtime dependency |
| Click | BSD-3-Clause | CLI framework |
| PyO3 | MIT/Apache-2.0 | Rust-Python bindings |
| ndarray | MIT/Apache-2.0 | Rust numerical arrays |
| ndarray-linalg | MIT/Apache-2.0 | Rust linear algebra |

The Python package and its locked runtime dependencies are listed in
`sbom.json`, which later releases than 0.25.0 attach. The file of 0.25.0 lists
the tools of the release job instead. The Rust crates are listed in
`scpn-control-rs/Cargo.lock`.

## Text and data mining reservation

The rightsholder, Miroslav Šotek (ANULUM), expressly reserves the use of the
works in this repository for text and data mining, including the collection of
this content for, and its use in, training, fine-tuning or evaluating machine
learning and artificial intelligence models, in accordance with Article 4(3) of
Directive (EU) 2019/790 and the national provisions transposing it.

No permission for such use has been granted beyond what the licence in
`LICENSE` grants. This reservation does not change that licence: uses the
licence permits remain permitted on its terms, including its attribution and
share-alike conditions.

Reservation made on 2026-10-19. Requests for permission: contact the
rightsholder through the contact listed in this repository.
