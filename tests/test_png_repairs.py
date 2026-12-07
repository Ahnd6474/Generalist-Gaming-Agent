import io
from pathlib import Path
import struct
import sys
import unittest
from PIL import Image,ImageCms
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from repair_png_profiles import repair_iccp_crc

def damage_crc(raw,target):
    broken=bytearray(raw);offset=8
    while offset<len(raw):
        n=struct.unpack('>I',raw[offset:offset+4])[0];kind=raw[offset+4:offset+8]
        if kind==target:broken[offset+8+n]^=1;return bytes(broken)
        offset+=n+12
    raise AssertionError('Chunk not found')

class PngRepairTests(unittest.TestCase):
    def test_profile_crc_repair_preserves_every_other_byte(self):
        profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        stream=io.BytesIO();Image.new('RGB',(8,8),(12,34,56)).save(stream,format='PNG',icc_profile=profile)
        original=stream.getvalue();fixed,changes,_=repair_iccp_crc(damage_crc(original,b'iCCP'))
        self.assertEqual(fixed,original);self.assertEqual(len(changes),1)
    def test_pixel_stream_damage_is_not_guessed(self):
        stream=io.BytesIO();Image.new('RGB',(8,8)).save(stream,format='PNG')
        with self.assertRaises(ValueError):repair_iccp_crc(damage_crc(stream.getvalue(),b'IDAT'))

if __name__=='__main__':unittest.main()
