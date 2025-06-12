data = {
    '1': {
        '1': {
            'Front': 'IMG_5211.JPG',
            'Side': 'IMG_5223.JPG',
            'Top': 'IMG_5382.JPG'
        },
        '2': {
            'Front': 'IMG_5397.jpg',
            'Side': 'IMG_5405.jpg',
            'Top': 'IMG_5495.jpg'
        },
        '3': {
            'Front': 'IMG_5520.JPG',
            'Side': 'IMG_5528.JPG',
            'Top': 'IMG_5610.JPG'
        }
    
    },
    '2': {
        '1': {
            'Front': 'IMG_5642.JPG',
            'Side': 'IMG_5629.JPG',
            'Top': 'IMG_5707.JPG'
        },
        '2': {
            'Front': 'IMG_5730.JPG',
            'Side': 'IMG_5736.JPG',
            'Top': 'IMG_5801.JPG'
        },
        '3': {
            'Front': 'IMG_5833.JPG',
            'Side': 'IMG_5871.JPG',
            'Top': 'IMG_5888.JPG'
        }
    
    },
    '3': {
        '1': {
            'Front': 'IMG_5900.JPG',
            'Side': 'IMG_5910.JPG',
            'Top': 'IMG_5989.JPG'
        }
    
    },
    '4': {
        '1': {
            'Front': 'IMG_6185.JPG',
            'Side': 'IMG_6164.JPG',
            'Top': 'IMG_6259.JPG'
        }
    
    },
    
    '5': {
        '1': {
            'Front': 'IMG_6270.png',
            'Side': 'IMG_6281.png',
            'Top': 'IMG_6351.png'
        }
    
    }
    
    
    

    
   
}


import json

with open('data/SFT_imageInfoes.json', 'w') as f:
    json.dump(data, f, indent=4)