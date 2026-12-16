Shader "Custom/BoardShader"
{
    Properties
    {
        _MainTex ("Sprite Texture", 2D) = "white" {}
        _LightTileCol("Light Tile Color", Color) = (1.0, 1.0, 1.0, 1.0)
        _DarkTileCol("Dark Tile Color", Color) = (0.0, 0.0, 0.0, 1.0)
        _BorderCol("Border Color", Color) = (0.1, 0.1, 0.1, 1.0)

        _ValidCol("Valid Color", Color) = (1, 1, 1, 1)
        _InvalidCol("Invalid Color", Color) = (1, 1, 1, 1)
        _SelectedCol("Selected Color Modifier", Color) = (1, 1, 1, 1)
        _GivenCol("Given Color", Color) = (1, 1, 1, 1)

        _BorderThickness("Border Thickness", float) = 0.2
        _SeamThickness("Border Thickness at Color Seams", float) = 0.3

        _FlashSpeed("Flash Speed", float) = 0.5
        _FadeTime("Fade Time", float) = 1.0
    }

    SubShader
    {
        Tags { "RenderType" = "Opaque" "RenderPipeline" = "UniversalPipeline" }

        Pass
        {
            HLSLPROGRAM

            #pragma vertex vert
            #pragma fragment frag

            #pragma target 4.5
            #pragma multi_compile_local _ _CELL_BUFFER_ON

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct cellData
            {
                uint flags;
                float time;
            };

            #if defined(_CELL_BUFFER_ON)
                StructuredBuffer<cellData> cellFlags;
            #endif
            
            //necessary for sprite
            TEXTURE2D(_MainTex);
            SAMPLER(sampler_MainTex);

            struct Attributes
            {
                float4 positionOS : POSITION;
                float2 uv : TEXCOORD0;
            };

            struct Varyings
            {
                float4 positionHCS : SV_POSITION;
                float2 uv : TEXCOORD0;
            };

            CBUFFER_START(UnityPerMaterial)
                float4 _LightTileCol;
                float4 _DarkTileCol;
                float4 _BorderCol;
                float4 _ValidCol;
                float4 _InvalidCol;
                float4 _SelectedCol;
                float4 _GivenCol;
                float _BorderThickness;
                float _SeamThickness;
                float _FlashSpeed;
                float _FadeTime;
            CBUFFER_END

            int _SelectedCell;

            float4 flagColorModifier(float4 baseCol, int coord)
            {
                float4 newCol = baseCol;
            #if defined(_CELL_BUFFER_ON)
            
                cellData d = cellFlags[coord];

                float time = _Time.y - d.time;
                uint flags = d.flags;
                
                bool correct = flags & 1u << 0;
                bool incorrect = flags & 1u << 1;
                bool given = flags & 1u << 2;

                //if(correct) return float4(0, 0, 0, 0);
                if(correct) return lerp(_ValidCol, baseCol, saturate(time * _FadeTime));
                if(incorrect) return lerp(baseCol, _InvalidCol, (sin(time * /*_FlashSpeed*/ 3) * 0.5 + 0.5) * 0.35);
                //if(given) return _ValidCol;

                if(coord == _SelectedCell)
                {
                    return _SelectedCol;
                }
            #endif

                return newCol;
            }

            Varyings vert(Attributes input)
            {
                Varyings output;
                output.positionHCS = TransformObjectToHClip(input.positionOS.xyz);
                output.uv = input.uv;
                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                input.uv.y = 1.0 - input.uv.y;
                int2 coords = floor(input.uv * 9);
                float2 positionInCell = frac(input.uv * 9);

                int coord = coords.x + coords.y * 9;
                bool isLightCol = coords.x / 3 == 1 ^ coords.y / 3 == 1;

                half4 color = 0;

                positionInCell = positionInCell > 0.5 ? 1.0 - positionInCell : positionInCell;

                bool isSeam = round(input.uv.x * 9) % 3 == 0 && positionInCell.x <= _SeamThickness || round(input.uv.y * 9) % 3 == 0 && positionInCell.y <= _SeamThickness;
                bool isBorder = positionInCell.x <= _BorderThickness || positionInCell.y <= _BorderThickness;
                if(isSeam || isBorder) color = _BorderCol;
                else
                {
                    color = isLightCol ? _LightTileCol : _DarkTileCol;

                    //apply flags
                    color = flagColorModifier(color, coord);
                }

                return color;
            }
            ENDHLSL
        }
    }
}
