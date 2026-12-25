import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import study as s

class DimensionStudyTests(unittest.TestCase):
    def test_protocol_constants_and_radix_products(self):
        self.assertEqual(math.prod(s.FACTORS_12),s.M)
        for d,radices in s.RADICES.items():
            self.assertEqual(len(radices),d); self.assertEqual(math.prod(radices),s.M)
        self.assertEqual(len(s.METHODS),15)

    def test_all_grid_rank_roundtrips(self):
        for radices in s.RADICES.values():
            for rank in range(s.M):
                self.assertEqual(s.digits_to_rank(s.rank_to_digits(rank,radices),radices),rank)
                self.assertEqual(s.grid_rank(s.grid_start(rank,radices),radices),rank)

    def test_grid_endpoints_and_ranges(self):
        for radices in s.RADICES.values():
            self.assertEqual(s.grid_rank(np.zeros(len(radices)),radices),0)
            self.assertEqual(s.grid_rank(np.ones(len(radices)),radices),s.M-1)
            for rank in (0,1,s.M//2,s.M-2,s.M-1):
                start=s.grid_start(rank,radices)
                self.assertTrue(np.all((start>0)&(start<1))); self.assertEqual(s.grid_rank(start,radices),rank)

    def test_permutation_validity_and_constructed_starts(self):
        for pid in (s.PATH_IDS[0],s.PATH_IDS[-1]):
            for rep in (0,3):
                initial=s.initial_tuple(pid,rep); p=s.generate_permutation(pid,rep); key=s.ordinary_key_vector(initial,pid,rep)
                self.assertTrue(np.array_equal(np.sort(p),np.arange(s.M,dtype=np.uint32)))
                specs=s.build_specs(initial,p,key)
                self.assertEqual(tuple(specs),s.METHODS)
                for spec in specs.values(): self.assertEqual(spec.decode(spec.initial),initial,spec.method)
                self.assertTrue(np.array_equal(specs['key_ordinary'].initial,specs['key_shuffled'].initial))

    def test_key_shuffle_fixes_only_required_start_mapping(self):
        pid=s.PATH_IDS[0]; rep=0; initial=s.initial_tuple(pid,rep); p=s.generate_permutation(pid,rep)
        rank=s.lexicographic_rank(initial,s.N); fixed=s.fixed_key_permutation(p,rank)
        self.assertEqual(int(fixed[rank]),rank); self.assertTrue(np.array_equal(np.sort(fixed),np.arange(s.M,dtype=np.uint32)))
        self.assertLessEqual(np.count_nonzero(fixed!=p),2)

    def test_inactive_coordinate_invariance(self):
        pid=s.PATH_IDS[0]; initial=s.initial_tuple(pid,0); p=s.generate_permutation(pid,0); key=s.ordinary_key_vector(initial,pid,0)
        specs=s.build_specs(initial,p,key)
        for method in ('block_padded12','lex_padded12'):
            spec=specs[method]; baseline=spec.decode(spec.initial)
            for j in range(1,12):
                changed=spec.initial.copy(); changed[j]=.01 if j%2 else .99
                self.assertEqual(spec.decode(changed),baseline)

    def test_each_grid_coordinate_is_active(self):
        pid=s.PATH_IDS[1]; initial=s.initial_tuple(pid,1); p=s.generate_permutation(pid,1); key=s.ordinary_key_vector(initial,pid,1)
        specs=s.build_specs(initial,p,key)
        for assignment in ('block','lex','scramble'):
            for d in (1,6,12):
                spec=specs[f'{assignment}_grid_{d}']; x=np.asarray([.25/r for r in s.RADICES[d]])
                baseline=spec.decode(x)
                for j,radix in enumerate(s.RADICES[d]):
                    changed=x.copy(); changed[j]=1.5/radix
                    self.assertNotEqual(spec.decode(changed),baseline,(assignment,d,j))

    def test_optimizer_stream_pairing_by_presented_dimension(self):
        a=s.optimizer_rng(s.PATH_IDS[0],0,'de',12).random(20)
        b=s.optimizer_rng(s.PATH_IDS[0],0,'de',12).random(20)
        c=s.optimizer_rng(s.PATH_IDS[0],0,'de',6).random(20)
        self.assertTrue(np.array_equal(a,b)); self.assertFalse(np.array_equal(a,c))

    def test_adapter_all_optimizers_budget_and_initial_coupling(self):
        pid=s.PATH_IDS[0]; rep=0; instance=s.generate_instance(pid); initial=s.initial_tuple(pid,rep)
        p=s.generate_permutation(pid,rep); specs=s.build_specs(initial,p,s.ordinary_key_vector(initial,pid,rep))
        for optimizer in s.OPTIMIZERS:
            result,trace=s.run_one(optimizer,specs['lex_grid_6'],instance,initial,pid,rep,p,budget=100)
            self.assertEqual(result['proposals'],100); self.assertEqual(result['valid_objective_calls'],100)
            self.assertEqual(tuple(result['initial_decoded_physical_tuple']),initial); self.assertEqual(result['failure_status'],'')
            self.assertEqual([r['proposals'] for r in trace],[1,100])

    def test_assets_roundtrip(self):
        inst=s.generate_instance(s.PATH_IDS[0])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'instance.npz'; s.instance_to_npz(inst,path); restored=s.instance_from_npz(path)
            self.assertEqual(inst,restored)

if __name__=='__main__': unittest.main(verbosity=2)
