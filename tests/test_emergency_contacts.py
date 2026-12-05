import unittest

from src.emergency_contacts import get_emergency_contacts, get_emergency_contacts_list


class TestEmergencyContacts(unittest.TestCase):
    def test_critical_and_high_include_hotlines(self):
        for severity in ("Critical", "High"):
            contacts = get_emergency_contacts(severity)
            for number in ("1784", "1669", "191", "199"):
                self.assertIn(number, contacts)

    def test_low_and_medium_return_empty(self):
        for severity in ("Low", "Medium"):
            self.assertEqual(get_emergency_contacts(severity), "")

    def test_get_emergency_contacts_list_structured(self):
        for severity in ("Critical", "High"):
            contacts = get_emergency_contacts_list(severity)
            self.assertEqual(len(contacts), 4)
            numbers = {c["number"] for c in contacts}
            self.assertEqual(numbers, {"1784", "1669", "191", "199"})
            for c in contacts:
                self.assertTrue(c["name"])
                self.assertTrue(c["description"])

        for severity in ("Low", "Medium"):
            self.assertEqual(get_emergency_contacts_list(severity), [])


if __name__ == "__main__":
    unittest.main()
