// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SCPN Control — Calendar year of a report.

//! The year changes at midnight UTC on the first of January, leap years included.

use control_control::utc_year;

/// Check the last second of a year and the first one of the next.
#[test]
fn the_year_changes_at_midnight_of_the_first_of_january() {
    // First second of the year, as `date -u -d YYYY-01-01 +%s` prints it.
    for (year, start) in [
        (1971, 31_536_000),
        (1973, 94_694_400),
        (2000, 946_684_800),
        (2001, 978_307_200),
        (2027, 1_798_761_600),
        (2101, 4_133_980_800),
        (2370, 12_622_780_800),
        (2401, 13_601_088_000),
    ] {
        assert_eq!(utc_year(start), year);
        assert_eq!(utc_year(start - 1), year - 1);
    }
    assert_eq!(utc_year(0), 1970);
}
