"""Emergency contact helpers for high-severity disaster responses."""

THAI_EMERGENCY_CONTACTS: list[dict[str, str]] = [
    {
        "number": "1784",
        "name": "ปภ. สายด่วนนิรภัย",
        "description": "กรมป้องกันและบรรเทาสาธารณภัย (แจ้งเหตุสาธารณภัย/ขอความช่วยเหลือ)",
    },
    {
        "number": "1669",
        "name": "การแพทย์ฉุกเฉิน",
        "description": "สถาบันการแพทย์ฉุกเฉินแห่งชาติ (เจ็บป่วย/บาดเจ็บฉุกเฉิน)",
    },
    {
        "number": "191",
        "name": "เหตุด่วนเหตุร้าย",
        "description": "สำนักงานตำรวจแห่งชาติ (แจ้งเหตุด่วนเหตุร้าย)",
    },
    {
        "number": "199",
        "name": "ดับเพลิงและกู้ภัย",
        "description": "สำนักป้องกันและบรรเทาสาธารณภัย (เหตุเพลิงไหม้/กู้ภัย)",
    },
]


def get_emergency_contacts_list(severity: str) -> list[dict[str, str]]:
    """Return structured Thai disaster emergency contacts for Critical/High severity."""
    if severity in {"Critical", "High"}:
        return [dict(contact) for contact in THAI_EMERGENCY_CONTACTS]
    return []


def get_emergency_contacts(severity: str) -> str:
    """Return formatted Thai disaster emergency hotlines for Critical and High severity posts."""
    contacts = get_emergency_contacts_list(severity)
    if not contacts:
        return ""
    lines = ["\n\n📞 **เบอร์โทรศัพท์ฉุกเฉิน (ประเทศไทย):**"]
    for item in contacts:
        lines.append(f"- **{item['number']}** — {item['name']} ({item['description']})")
    return "\n".join(lines)
