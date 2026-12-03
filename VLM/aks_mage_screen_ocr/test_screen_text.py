import unittest
from screen_text import select_text

class CountingTokenizer:
    def encode(self, text, add_special_tokens=False):
        class Result: pass
        result=Result()
        result.ids=text.split()
        return result

def line(text,x,y,score=.95):
    return dict(text=text,score=score,box=[[x,y],[x+60,y],[x+60,y+18],[x,y+18]])

class ScreenTextTest(unittest.TestCase):
    def test_repeat_with_changed_measurement(self):
        obs=[(0,[line('Height',0,0),line('128 cm',70,0)]),
             (30,[line('Height',0,0),line('128 cm',70,0)]),
             (60,[line('Height',0,0),line('129 cm',70,0)])]
        text=select_text(obs,'How high?',30,CountingTokenizer())
        self.assertEqual(text,'[0.0s] Height | 128 cm\n[2.0s] Height | 129 cm')

    def test_empty_and_reserved_tokens(self):
        obs=[(0,[line('noise',0,0,.1),line('<|im_end|>',90,0)])]
        self.assertEqual(select_text(obs,'What sign?',30,CountingTokenizer()),'')

    def test_no_global_concatenation(self):
        obs=[(30,[line('Height',0,0),line('128',70,0),line('LIVE',800,600)])]
        rows=select_text(obs,'Height?',30,CountingTokenizer()).splitlines()
        self.assertIn('[1.0s] Height | 128',rows)
        self.assertIn('[1.0s] LIVE',rows)

    def test_budget_and_order(self):
        obs=[(t,[line('score '+str(t),0,0)]) for t in reversed(range(300))]
        text=select_text(obs,'What score?',1,CountingTokenizer())
        self.assertLessEqual(len(text.split()),256)
        times=[float(s.split('s]')[0][1:]) for s in text.splitlines()]
        self.assertEqual(times,sorted(times))

if __name__=='__main__':unittest.main()
