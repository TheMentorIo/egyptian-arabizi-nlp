import csv
import io
import unittest
from unittest.mock import patch

from experiments.data_validation.data_validation import profile
from experiments.data_validation.revised import recover


class TraceabilityTests(unittest.TestCase):
    def test_multiline_and_conflicting_sources(self):
        rows = csv.DictReader(io.StringIO('ID,Franco,Egyptian\n1,"3amel\neh 32",عامل ايه ٣٢\n2,3amel eh 32,عامل ازاي\n3,,\n'))
        counts = profile(rows)["counts"]
        self.assertEqual(counts["records"],3)
        for key in ("empty_franco","empty_egyptian","conflicting_normalized_source_groups","unequal_nonempty_lines"):
            self.assertEqual(counts[key],1)
        self.assertEqual(counts["arabizi_digit_next_to_latin"],2)
        self.assertEqual(counts["standalone_number"],2)

    def test_duplicate_id(self):
        r = dict(ID="1",Franco="hello",Egyptian="أهلا")
        with self.assertRaises(ValueError):
            profile([r,r])

    def test_shifted_equal_count_and_spans(self):
        f="heading only xyz\nn2l w t7weel el ta2a\nana 3ayz aroo7 el gam3a"
        a="نقل وتحويل الطاقة\nأنا عايز أروح الجامعة\nعنوان مختلف هنا"
        out=list(recover(dict(ID="1",Franco=f,Egyptian=a)))
        self.assertEqual([(p[1],p[2]) for p in out],list(zip(f.splitlines()[1:],a.splitlines()[:2])))
        for _,x,y,_,_,_,fs,ars in out:
            self.assertEqual(" ".join(f[s:e] for s,e in fs),x)
            self.assertEqual(" ".join(a[s:e] for s,e in ars),y)

    def test_numbers_and_copied_arabic(self):
        for f,a in [("ana 3ayz 32","انا عايز ٣٣"),("أنا رايح Cairo","أنا رايح Cairo")]:
            self.assertEqual(list(recover(dict(ID="1",Franco=f,Egyptian=a))),[])

    def test_fallback_revalidated(self):
        with patch("cleaning.clean_v2._split_or_accept",return_value=[("32","٣٣",1,1.0,"legacy_clause")]):
            self.assertEqual(list(recover(dict(ID="1",Franco="32",Egyptian="٣٣"))),[])

    def test_numeric_omission_and_equivalent_scripts(self):
        from experiments.data_validation.revised import final_check
        self.assertFalse(final_check("sana 1992","سنة",1))
        self.assertFalse(final_check("10 12","١٢ ١٠",1))
        self.assertTrue(final_check("3ayz 32","عايز ٣٢",1))

    def test_stale_manifest_and_invalid_offsets(self):
        import tempfile
        from pathlib import Path
        from experiments.data_validation.release import require_manifest, rebuild
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            require_manifest(path,{"source":"a","threshold":1})
            require_manifest(path,{"source":"a","threshold":1})
            with self.assertRaises(ValueError):
                require_manifest(path,{"source":"a","threshold":2})
        self.assertEqual(rebuild("aa\n bb", "0-2,4-6"),"aa bb")
        with self.assertRaises(ValueError):
            rebuild("a","0-2")

    def test_source_groups_fail_closed(self):
        import tempfile
        from pathlib import Path
        from experiments.data_validation.data_validation import frozen_groups
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"split.csv"
            for value in ("1,x,train\n1,x,train","1,x,train\n2,x,development","1,x,typo"):
                p.write_text("ID,source_group,split\n"+value+"\n")
                with patch("experiments.data_validation.data_validation.SPLIT",p), self.assertRaises(ValueError):
                    frozen_groups()

    def test_statistical_training_tiers(self):
        import tempfile
        from pathlib import Path
        from modeling.models.statistical_lm import _iter_clean_train_rows
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"train.tsv"
            p.write_text("Franco\tEgyptian\ttier\tsim\na\tا\t1\t0.8\nb\tب\t2\t0.62\n")
            self.assertEqual(len(list(_iter_clean_train_rows(p,min_sim=.58))),1)
            self.assertEqual(len(list(_iter_clean_train_rows(p,min_sim=.58,max_tier=2))),2)

    def test_phonetic_digits_are_preserved(self):
        from experiments.data_validation.revised import final_check
        self.assertTrue(final_check("mn 72 el sett","من حق الست",1))
        self.assertTrue(final_check("b12 na2wa","ب12 نواة",1))
        self.assertTrue(final_check("3ayz 16 kitab","عايز ستاشر كتاب",1))

    def test_partial_source_and_joined_lines(self):
        from experiments.data_validation.revised import locate
        from experiments.data_validation.release import rebuild,compact
        text="heading\r\n n2l w t7weel\n el ta2a\nfooter"
        spans=locate(text,"n2l w t7weel el ta2a",0)
        self.assertEqual(len(spans),2)
        self.assertEqual(rebuild(text,compact(spans)),"n2l w t7weel el ta2a")

    def test_transformer_position_extension_roundtrip(self):
        import torch
        from modeling.models.seq2seq_transformer import PositionalEncoding
        model=PositionalEncoding(16,96)
        restored=PositionalEncoding(16,96)
        restored.load_state_dict(model.state_dict())
        for length in (24,96,127):
            x=torch.zeros(1,length,16)
            pred=restored(x)
            self.assertEqual(tuple(pred.shape),(1,length,16))
            self.assertTrue(torch.equal(pred[:,:24],model.pe[:,:24]))
        self.assertEqual(tuple(restored.state_dict()["pe"].shape),(1,96,16))

    def test_document_balanced_sample(self):
        from experiments.data_validation.sampling_comparison import samples
        rows=[dict(ID=str(i),Franco="ana 3ayz aroo7 el gam3a ya sa7by",Egyptian="أنا عايز أروح الجامعة يا صاحبي",
                   tier="1",sim="1.0") for i in range(48)]
        allowed={r["ID"] for r in rows}
        first=samples(iter(rows),12,False,70,allowed)
        sample=samples(iter(rows),12,True,70,allowed)
        self.assertEqual(sample,samples(iter(rows),12,True,70,allowed))
        self.assertNotEqual(sample,first)
        self.assertTrue(all(r[3] in allowed for r in sample))
        with self.assertRaises(ValueError):
            samples(iter(rows),12,True,70,set())

    def test_candidate_resume_and_partition_precedence(self):
        import json
        import tempfile
        from contextlib import ExitStack
        from pathlib import Path
        from experiments.data_validation import data_validation as d, release
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as changes:
            root=Path(tmp)
            raw=root/"dataset.csv"
            raw.write_text("ID,Franco,Egyptian\n1,ana 3ayz aroo7 el gam3a,أنا عايز أروح الجامعة\n"
                           "2,ana 3ayz aroo7 el gam3a,أنا عايز أروح الجامعة\n"
                           "3,n2l w t7weel el ta2a,نقل وتحويل الطاقة\n")
            split=root/"source_split.csv"
            split.write_text("ID,source_group,split\n1,g1,train\n2,g2,evaluation\n3,g3,train\n")
            (root/"partitions.json").write_text(json.dumps({"files":{"source_split.csv":d.digest(split)}}))
            (root/"profile.json").write_text(json.dumps({"source_sha256":d.digest(raw)}))
            for k,v in {"RAW":raw,"EXPECTED":d.digest(raw),"OUT":root,"CHUNK":1}.items():
                changes.enter_context(patch.object(release,k,v))
            changes.enter_context(patch.object(d,"OUT",root))
            # Simulate historical dev/review input containing only headers.
            original_open=Path.open
            def scoped_open(path,*args,**kwargs):
                if path.parent==release.PROJECT/"results/pairs_v2":
                    return io.StringIO("ID\tFranco\tEgyptian\n")
                return original_open(path,*args,**kwargs)
            changes.enter_context(patch.object(Path,"open",scoped_open))
            release.build()
            before=(root/"candidate_release.json").read_text()
            (root/"candidate/shards/0001.sha256").unlink()
            release.build()
            self.assertEqual((root/"candidate_release.json").read_text(),before)
            self.assertEqual(json.loads(before)["counts"]["overlap_removed"],1)

    def test_paired_document_interval(self):
        from experiments.data_validation.sampling_comparison import paired_interval
        self.assertEqual(paired_interval({"1":[2,10]},{"1":[1,10]},20),[-.1,-.1])
        with self.assertRaises(ValueError):
            paired_interval({"1":[1,10]},{"2":[1,10]},20)

    def test_full_training_delta_reconciles_per_parent(self):
        from experiments.data_validation.compare_releases import compare
        def row(rid, text, tier="1"):
            return {"ID":rid,"Franco":text,"Egyptian":text,"tier":tier,"source":"eq_line"}
        before=[row("a","keep"),row("a","original"),row("c","only in old")]
        after=[row("a","keep","2"),row("b","only in new")]
        result=compare(before,after,["a","b","c"])
        counts=result["counts"]
        self.assertEqual((counts["retained_pairs"],counts["removed_pairs"],counts["added_pairs"]),(1,2,1))
        self.assertEqual(counts["documents_with_changed_pairs"],3)
        self.assertEqual(counts["tier_changes"],1)
        with self.assertRaises(ValueError):
            compare(before,after,["a","b"])
